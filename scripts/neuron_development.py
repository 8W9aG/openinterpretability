"""Follow Pythia-70m's VERIFIED poles back through its training checkpoints (issue #3376).

Pythia publishes its training run at many steps (``revision="step<N>"``). At each step in
:data:`STEPS`, this loads the model with the registry's loader. It measures each VERIFIED
pole with the review's own code (``submission_unit`` and ``peak_strength``):

* ``specificity`` and ``sensitivity``: the pass rates of the pole's recorded hard negatives
  and holdouts. A probe is active at or above 0.25 times the pole's scale at this step.
  The scale is the record's ``max_activation``, times this step's maximum over the windows
  divided by the last step's. At the last step it is the review's own line. ``holds`` says
  whether both rates reach the record's own gates (its policy).
* ``r_final``: the Pearson correlation between the pole's peak strength over fixed corpus
  windows at this step and at the last step. It says how far the pole is formed.
* ``max``: the step's maximum peak strength over the windows.

Each step also gets the mean next-token loss on the same windows. The rows go to
``--out``; nothing is written in ``wiki/``::

    uv run python scripts/neuron_development.py --out papers/neuron-development/results.jsonl

``--model`` reads another run of the model, such as a PolyPythias seed (#5713). Its slug
(``/`` becomes ``--``) chooses the records under ``--wiki-dir``. So the seed's records can
live outside the registry, for example in ``papers/neuron-development/seed1``.

``--probe-set DIR`` measures a second, independent probe set in place of each record's probes
(#5556). ``DIR`` holds one ProbeSet JSON for each pole, ``<layer>-<neuron>.probes.json``, such
as ``L4-N216-positive.probes.json``. Only the poles with a file there are measured.
"""

from __future__ import annotations

import json
import math
from functools import partial
from pathlib import Path

import click
import torch

MODEL = "EleutherAI/pythia-70m"
SLUG = "EleutherAI--pythia-70m"
# Log-spaced early, where Pythia saves densely, then doubling to the end of training.
STEPS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512,
         1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 143000)  # fmt: skip
LINE = 0.25  # the review's activation threshold, a share of the pole's maximum
BORN = 0.8  # a pole is formed from the first step after which r_final stays ≥ this and it holds
# The poles of the paper's first run (2026-11-16), reported beside the full set (#4881).
FIRST_RUN = (
    "EleutherAI--pythia-70m/L5/N674-positive",
    "EleutherAI--pythia-70m/L5/N655-positive",
    "EleutherAI--pythia-70m/L4/N566-positive",
    "EleutherAI--pythia-70m/L5/N1256-positive",
    "EleutherAI--pythia-70m/L4/N751-positive",
    "EleutherAI--pythia-70m/L2/N1181-positive",
    "EleutherAI--pythia-70m/L4/N812-positive",
    "EleutherAI--pythia-70m/L4/N216-positive",
    "EleutherAI--pythia-70m/L1/N535-positive",
)


def slug_of(model: str) -> str:
    """The registry slug of ``model``: its Hugging Face repo with ``/`` as ``--``.

    Args:
        model: Hugging Face repo name, such as ``EleutherAI/pythia-70m-seed1``.

    Returns:
        The slug, such as ``EleutherAI--pythia-70m-seed1``.
    """
    return model.replace("/", "--")


def verified_records(wiki_dir: Path, slug: str = SLUG) -> list[dict]:
    """The newest record of each pole of the model, for the poles where it is VERIFIED.

    A pole whose newest record is not VERIFIED is left out, even with an older VERIFIED
    record: a later review didn't confirm it (#4881).

    Args:
        wiki_dir: Root wiki directory containing experiment records.
        slug: Slug of the model whose records to read.
    """
    return [r for r in _newest(wiki_dir, slug).values() if r["verdict"]["status"] == "VERIFIED"]


def left_out(wiki_dir: Path, slug: str = SLUG) -> list[str]:
    """The poles with a VERIFIED record whose newest record is not VERIFIED.

    Args:
        wiki_dir: Root wiki directory containing experiment records.
        slug: Slug of the model whose records to read.
    """
    verified = {
        f"{p.parent.parent.name}/{p.parent.name}"
        for p in wiki_dir.glob(f"experiments/{slug}/L*/N*/*.json")
        if json.loads(p.read_text(encoding="utf-8"))["verdict"]["status"] == "VERIFIED"
    }
    newest = _newest(wiki_dir, slug)
    return sorted(p for p in verified if newest[p]["verdict"]["status"] != "VERIFIED")


def _newest(wiki_dir: Path, slug: str = SLUG) -> dict[str, dict]:
    """Each pole's newest record, by pole, in the order of their file names.

    Args:
        wiki_dir: Root wiki directory containing experiment records.
        slug: Slug of the model whose records to read.
    """
    newest: dict[str, tuple[str, dict]] = {}
    for path in sorted(wiki_dir.glob(f"experiments/{slug}/L*/N*/*.json")):
        pole = f"{path.parent.parent.name}/{path.parent.name}"
        if pole not in newest or path.name > newest[pole][0]:
            record = json.loads(path.read_text(encoding="utf-8"))
            record["_slug"] = f"{slug}/{pole}"  # the pole's slug, from where its record lives
            newest[pole] = (path.name, record)
    ordered = sorted(newest.items(), key=lambda kv: kv[1][0])
    return {pole: record for pole, (_, record) in ordered}


def probes_of(record: dict) -> list[tuple[str, bool]]:
    """The record's probes as (text, expected active).

    If :func:`with_probe_set` gave the record a second probe set, this returns that set.

    Args:
        record: Loaded JSON audit record for one pole.
    """
    if "_probes" in record:
        return record["_probes"]
    return [
        (t["prompt"], bool(t["expected_active"]))
        for t in record["verdict"]["adversarial_test_results"]
        if t["kind"] in ("positive_holdout", "hard_negative")
        and t.get("expected_active") is not None
    ]


def with_probe_set(records: list[dict], directory: Path, slug: str = SLUG) -> list[dict]:
    """The records that have a ProbeSet file in ``directory``, each with that set attached.

    The set goes in the record's ``_probes`` key, which :func:`probes_of` reads. A record
    with no file in ``directory`` is left out.

    Args:
        records: Records from :func:`verified_records`.
        directory: Folder with one ``<layer>-<neuron>.probes.json`` for each pole.
        slug: Slug of the model that the records belong to.
    """
    out = []
    for record in records:
        name = record["_slug"].removeprefix(f"{slug}/").replace("/", "-")
        path = directory / f"{name}.probes.json"
        if path.is_file():
            probes = json.loads(path.read_text(encoding="utf-8"))["probes"]
            pairs = [(p["text"], bool(p["expected_active"])) for p in probes]
            out.append({**record, "_probes": pairs})
    return out


def pass_rate(
    strengths: list[float | None], expected: list[bool], line: float, want: bool
) -> float:
    """The share of the measured probes that expect ``want`` and pass at ``line``.

    Args:
        strengths: Peak activation measured on each probe, or ``None`` if missing.
        expected: Expected active flag for each probe.
        line: Activation threshold separating active from inactive probes.
        want: Target expected class to score (``True`` or ``False``).
    """
    got = [(s >= line) == want for s, e in zip(strengths, expected, strict=True)
           if e == want and s is not None]  # fmt: skip
    return sum(got) / len(got) if got else math.nan


def pearson(a: list[float], b: list[float]) -> float:
    """The Pearson correlation of two equal-length lists; NaN when one is constant.

    Args:
        a: First sequence of numeric values.
        b: Second sequence of numeric values.
    """
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    va, vb = sum((x - ma) ** 2 for x in a), sum((y - mb) ** 2 for y in b)
    return cov / math.sqrt(va * vb) if va > 0 and vb > 0 else math.nan


def born_at(rows: list[dict]) -> int | None:
    """The first step from which ``r_final`` stays at or above BORN and the hypothesis holds.

    Args:
        rows: Per-step measurement rows for one pole, in step order.
    """
    for i, row in enumerate(rows):
        if all(r["r_final"] >= BORN and r["holds"] for r in rows[i:]):
            return row["step"]
    return None


@torch.no_grad()
def window_loss(runner, windows: list[str]) -> float:
    """The mean next-token loss over ``windows``.

    Args:
        runner: Loaded model runner providing ``tokenizer`` and ``model``.
        windows: Corpus text windows to evaluate.
    """
    total, count = 0.0, 0
    for text in windows:
        ids = runner.tokenizer(text, return_tensors="pt").input_ids.to(runner.model.device)
        if ids.shape[1] < 2:
            continue
        out = runner.model(ids, labels=ids)
        total += float(out.loss) * (ids.shape[1] - 1)
        count += ids.shape[1] - 1
    return total / count


def parse_revisions(
    revisions: tuple[str, ...], steps: tuple[int, ...] = ()
) -> list[tuple[int, str]]:
    """Build an ordered ``(step, revision)`` list from ``--revision`` or ``--step``.

    Args:
        revisions: Entries in ``STEP=REVISION`` form, such as ``0=stage1-step0-tokens0B``.
        steps: Pythia step numbers; each maps to ``f"step{step}"``.

    Raises:
        click.UsageError: If both ``revisions`` and ``steps`` are given.
        click.BadParameter: If a revision entry is malformed or repeats a step.
    """
    if revisions and steps:
        raise click.UsageError("Pass either --step or --revision, not both.")
    if not revisions:
        chosen = sorted(steps) if steps else list(STEPS)
        return [(s, f"step{s}") for s in chosen]
    # Explicit STEP=REVISION pairs support checkpoints that do not use Pythia's step<N> names.
    parsed: dict[int, str] = {}
    for entry in revisions:
        if "=" not in entry:
            raise click.BadParameter(f"Expected STEP=REVISION, got {entry!r}.")
        raw_step, rev = entry.split("=", 1)
        rev = rev.strip()
        try:
            step = int(raw_step.strip())
        except ValueError as err:
            raise click.BadParameter(f"Invalid step in {entry!r}.") from err
        if step < 0 or not rev:
            raise click.BadParameter(f"Expected non-negative STEP and REVISION, got {entry!r}.")
        if step in parsed:
            raise click.BadParameter(f"Duplicate step {step} in --revision.")
        parsed[step] = rev
    return sorted(parsed.items())


def shared_window_strengths(
    runner, units: list[tuple[str, object]], windows: list[str]
) -> dict[str, list[float | None]]:
    """Measure every ``NeuronUnit`` over ``windows`` in one forward pass per window.

    Args:
        runner: Loaded model runner providing ``layer_activations``.
        units: ``(slug, NeuronUnit)`` pairs to score on each window.
        windows: Fixed corpus windows to evaluate.

    Returns:
        Mapping from pole slug to peak strength per window, matching :func:`peak_strength`.
    """
    from openinterpretability.harness.hooks import pole_strength

    out: dict[str, list[float | None]] = {slug: [] for slug, _ in units}
    if not units:
        return out
    layers = sorted({u.ident.layer for _, u in units})
    for text in windows:
        acts = runner.layer_activations(text, layers)
        for slug, unit in units:
            raw = acts[unit.ident.layer][0, int(unit.skip_first) :, unit.ident.neuron_idx]
            strengths = pole_strength(raw, unit.ident.pole)
            out[slug].append(float(strengths.max()) if strengths.numel() else None)
    return out


def measure_step(
    step: int,
    records: list[dict],
    texts: list[str],
    device: str,
    model: str = MODEL,
    revision: str | None = None,
) -> tuple:
    """Each pole's strengths over the windows and probes at ``step``, and the step's loss.

    Args:
        step: Training checkpoint step number to load.
        records: Audit records for the poles to measure.
        texts: Fixed corpus windows to score at this step.
        device: PyTorch device string passed to the model loader.
        model: Hugging Face repo of the training run to load.
        revision: Explicit Hugging Face revision name, or ``None`` for ``f"step{step}"``.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.core.schemas import AuditRecord
    from openinterpretability.harness.runtime.layer_major import map_layer_major, prompt_tokens
    from openinterpretability.harness.units import NeuronUnit, peak_strength, submission_unit

    rev = f"step{step}" if revision is None else revision
    runner = _load_runner(model, device, "float32", rev)
    windows = texts
    units = []
    for record in records:
        data = {k: v for k, v in record.items() if not k.startswith("_")}
        # JSON mode: a strict model rejects the record's timestamp strings in Python mode.
        units.append(
            (record, submission_unit(AuditRecord.model_validate_json(json.dumps(data)).submission))
        )
    neuron_units = [(r["_slug"], u) for r, u in units if isinstance(u, NeuronUnit)]
    shared = shared_window_strengths(runner, neuron_units, windows)
    out = {}
    for record, unit in units:
        probe_texts = [t for t, _ in probes_of(record)]
        if record["_slug"] in shared:
            probe_strengths = map_layer_major(
                runner, partial(peak_strength, runner, unit), probe_texts,
                tokens=prompt_tokens(runner, probe_texts), logits=False,
            )  # fmt: skip
            out[record["_slug"]] = [*shared[record["_slug"]], *probe_strengths]
        else:
            everything = [*windows, *probe_texts]
            out[record["_slug"]] = map_layer_major(
                runner, partial(peak_strength, runner, unit), everything,
                tokens=prompt_tokens(runner, everything), logits=False,
            )  # fmt: skip
    loss = window_loss(runner, windows)
    del runner
    if torch.backends.mps.is_available():  # pragma: no cover - MPS only
        torch.mps.empty_cache()
    return out, loss


def measure_pole(record: dict, by_step: dict, steps: tuple, n_windows: int) -> list[dict]:
    """One pole's row at each step, from its strengths over the windows and its probes.

    Args:
        record: Audit record for the pole being summarized.
        by_step: Measured window and probe strengths keyed by step then pole slug.
        steps: Ordered tuple of checkpoint steps included in ``by_step``.
        n_windows: Number of leading entries in each strength list from windows.
    """
    slug = record["_slug"]
    expected = [e for _, e in probes_of(record)]
    policy = record["verdict"]["policy"]
    final = [s or 0.0 for s in by_step[steps[-1]][slug][:n_windows]]
    final_top = max(final)
    pole_rows, previous = [], None
    for step in steps:
        strengths = by_step[step][slug]
        win, probe = strengths[:n_windows], strengths[n_windows:]
        here = [s or 0.0 for s in win]
        top = max((s for s in win if s is not None), default=0.0)
        scale = record["submission"]["max_activation"] * top / final_top if final_top else 0
        spec = pass_rate(probe, expected, LINE * scale, want=False)
        sens = pass_rate(probe, expected, LINE * scale, want=True)
        pole_rows.append({
            "table": "pole", "slug": slug, "step": step, "max": round(top, 5),
            "r_final": round(pearson(here, final), 4),
            # with the checkpoint before: drift against formation (#4156)
            "r_prev": None if previous is None else round(pearson(here, previous), 4),
            "specificity": round(spec, 4), "sensitivity": round(sens, 4),
            "holds": spec >= policy["min_specificity"] and sens >= policy["min_sensitivity"],
        })  # fmt: skip
        previous = here
    return pole_rows


def assemble_rows(
    selection: dict,
    model: str,
    records: list[dict],
    by_step: dict[int, dict],
    checkpoints: list[tuple[int, str]],
    losses: dict[int, float],
    n_windows: int,
    include_revision: bool,
) -> list[dict]:
    """Assemble the full JSONL output rows for a run.

    Args:
        selection: Metadata row describing the selected poles.
        model: Hugging Face repo of the training run.
        records: Verified audit records measured in the run.
        by_step: Per-step measurement maps returned by :func:`measure_step`.
        checkpoints: Ordered ``(step, revision)`` pairs measured in this run.
        losses: Mean next-token loss by step.
        n_windows: Number of corpus windows scored at each step.
        include_revision: Whether to include the ``revision`` name on ``loss`` rows.
    """
    ordered_steps = tuple(step for step, _ in checkpoints)
    # The "first" row names the first 9 poles, which belong to the original run only.
    rows = [selection, *([{"table": "first", "slugs": list(FIRST_RUN)}] if model == MODEL else [])]
    for record in records:
        pole_rows = measure_pole(record, by_step, ordered_steps, n_windows)
        rows += pole_rows
        explanation = record["submission"]["natural_language_explanation"]
        rows.append({"table": "born", "slug": record["_slug"], "step": born_at(pole_rows),
                     "explanation": explanation})  # fmt: skip
    for s, rev in checkpoints:
        row = {"table": "loss", "step": s, "loss": round(losses[s], 5)}
        if include_revision:
            row["revision"] = rev
        rows.append(row)
    return rows


@click.command()
@click.option("--model", default=MODEL, show_default=True, help="The training run to read.")
@click.option("--wiki-dir", type=click.Path(file_okay=False, path_type=Path), default=Path("wiki"))
@click.option(
    "--corpus", type=click.Path(dir_okay=False, path_type=Path), default=Path("corpus.jsonl")
)
@click.option("--windows", default=300, show_default=True, help="Fixed corpus windows.")
@click.option("--window-tokens", default=64, show_default=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--step", "steps", multiple=True, type=int, help="Default: each of STEPS.")
@click.option(
    "--revision",
    "revisions",
    multiple=True,
    help="Explicit STEP=REVISION pairs for non-Pythia runs, e.g. 0=stage1-step0-tokens0B.",
)
@click.option("--pole", "poles", multiple=True, help="Only these poles, e.g. L5/N655-positive.")
@click.option(
    "--probe-set",
    type=click.Path(file_okay=False, exists=True, path_type=Path),
    default=None,
    help="Measure the ProbeSet files in this folder in place of the records' probes.",
)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(
    model, wiki_dir, corpus, windows, window_tokens, device, steps, revisions, poles, probe_set, out
):
    """Measure every VERIFIED pole of the run at each checkpoint.

    Args:
        model: Hugging Face repo of the training run, such as a PolyPythias seed.
        wiki_dir: Root wiki directory containing experiment records.
        corpus: JSONL corpus file used to sample fixed text windows.
        windows: Number of corpus windows to evaluate.
        window_tokens: Token length of each corpus window.
        device: PyTorch device string for model execution.
        steps: Checkpoint step numbers to evaluate, or empty for :data:`STEPS`.
        revisions: Explicit ``STEP=REVISION`` pairs for models without ``step<N>`` branches.
        poles: Optional pole slugs to filter by.
        probe_set: Folder of second probe sets, or ``None`` for the records' own probes.
        out: JSONL file path to write the result rows to.
    """
    from datetime import UTC, datetime

    from openinterpretability.cli import _load_runner
    from openinterpretability.harness.scoring.explanation_scores import cut_windows

    checkpoints = parse_revisions(revisions, steps)
    slug = slug_of(model)
    records = verified_records(wiki_dir, slug)
    if poles:
        records = [r for r in records if r["_slug"].removeprefix(f"{slug}/") in poles]
    if probe_set:
        records = with_probe_set(records, probe_set, slug)
    selection = {"table": "selection", "model": model,
                 "date": f"{datetime.now(UTC):%Y-%m-%d}",
                 "poles": len(records), "left_out": left_out(wiki_dir, slug),
                 "probe_set": str(probe_set) if probe_set else None}  # fmt: skip
    docs = [json.loads(line)["text"] for line in corpus.read_text().splitlines()[-200:]]
    final = _load_runner(model, "cpu", "float32", checkpoints[-1][1])
    texts = cut_windows(final, docs, window_tokens)[:windows]
    del final
    click.echo(f"{len(records)} VERIFIED poles, {len(texts)} windows, {len(checkpoints)} steps")

    by_step, losses = {}, {}
    for step, revision in checkpoints:
        by_step[step], losses[step] = measure_step(
            step, records, texts, device, model, revision=revision
        )
        click.echo(f"step {step} ({revision}): loss {losses[step]:.3f}")

    rows = assemble_rows(
        selection, model, records, by_step, checkpoints, losses, len(texts), bool(revisions)
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    click.echo(f"wrote {len(rows)} rows → {out}")


if __name__ == "__main__":
    main()
