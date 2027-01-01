"""Granger causality between Pythia-70m's VERIFIED poles across its training checkpoints (#4588).

Two commands:

* ``measure`` loads Pythia-70m at each evenly spaced checkpoint in :data:`STEPS`. It takes
  the VERIFIED poles that ``scripts/neuron_development.py`` selects. For each pole it records
  the mean peak activation on the pole's :data:`TOP` top windows at the last step (``top``).
  It also records the mean peak activation on all the windows (``mean``). Each step also
  gets the mean next-token loss. The rows go to ``--out`` as they are measured, so a stopped
  run continues from where it stopped::

      uv run python scripts/granger_development.py measure \\
          --out papers/granger-development/results.series.jsonl

* ``analyse`` reads those rows and writes the Granger tests, their nulls, the conditioned
  tests and the comparison with the layer order and the wiring::

      uv run python scripts/granger_development.py analyse \\
          --series papers/granger-development/results.series.jsonl \\
          --out papers/granger-development/results.jsonl

The statistics, the nulls and the wiring are in ``scripts/granger_stats.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from granger_stats import (  # noqa: E402 - a module beside this one
    FDR,
    MAX_LAG,
    SEED,
    adf_critical,
    adf_stat,
    bh,
    granger_matrix,
    mean_of_others,
    null_counts,
    order_p,
    permutation_p,
    pole_parts,
    wiring,
)
from neuron_development import MODEL, verified_records  # noqa: E402

# Pythia saves a checkpoint each 1,000 steps from step 1,000. Granger's lagged regression needs
# equal time steps, so the log-spaced checkpoints before step 1,000 are not used.
STEPS = tuple(range(1000, 143001, 1000))
TOP = 30  # the pole's top windows at the last step, whose mean activation is the main series
NULL_DRAWS = 100  # draws for each null, on the main series only (19 s per draw at 693 poles)
PERMUTATIONS = 5000  # for the layer-order test and the wiring test
SERIES = ("top", "mean")  # the two scalars per pole and step; "top" is the main one


# ── Commands ───────────────────────────────────────────────────────────────────────────────


@click.group()
def cli():
    """Granger causality between Pythia-70m's VERIFIED poles across training checkpoints."""


def _done_steps(out: Path) -> set[int]:
    """The steps that ``out`` already has a loss row for.

    Args:
        out: The series file, which may not exist.
    """
    if not out.is_file():
        return set()
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    return {r["step"] for r in rows if r["table"] == "loss"}


def _drop_checkpoint(revision: str, keep: set[str]) -> None:
    """Delete ``revision`` of the model from the Hugging Face cache, unless it is in ``keep``.

    Args:
        revision: A revision name such as ``step1000``.
        keep: Revision names that were in the cache before the run.
    """
    from huggingface_hub import scan_cache_dir

    if revision in keep:
        return
    cache = scan_cache_dir()
    hashes = [
        rev.commit_hash
        for repo in cache.repos if repo.repo_id == MODEL
        for rev in repo.revisions if revision in rev.refs
    ]  # fmt: skip
    if hashes:
        cache.delete_revisions(*hashes).execute()


@cli.command()
@click.option("--wiki-dir", type=click.Path(file_okay=False, path_type=Path), default=Path("wiki"))
@click.option(
    "--corpus", type=click.Path(dir_okay=False, path_type=Path), default=Path("corpus.jsonl")
)
@click.option("--windows", default=300, show_default=True, help="Fixed corpus windows.")
@click.option("--window-tokens", default=64, show_default=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--step", "steps", multiple=True, type=int, help="Default: each of STEPS.")
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def measure(  # long-function: one pass over the checkpoints, with its setup
    wiki_dir, corpus, windows, window_tokens, device, steps, out
):  # pragma: no cover
    """Measure each VERIFIED pole's series at each step, and append the rows to ``--out``.

    Args:
        wiki_dir: Root wiki directory containing experiment records.
        corpus: JSONL corpus file used to sample fixed text windows.
        windows: Number of corpus windows to evaluate.
        window_tokens: Token length of each corpus window.
        device: PyTorch device string for model execution.
        steps: Checkpoint steps to measure, or empty for :data:`STEPS`.
        out: JSONL file that the rows are appended to.
    """
    from datetime import UTC, datetime

    from huggingface_hub import scan_cache_dir
    from neuron_development import window_loss

    from openinterpretability.cli import _load_runner
    from openinterpretability.core.schemas import AuditRecord
    from openinterpretability.harness.hook_helpers import pole_strength
    from openinterpretability.harness.scoring.explanation_scores import cut_windows
    from openinterpretability.harness.units import NeuronUnit, peak_strength, submission_unit

    keep = {
        ref for repo in scan_cache_dir().repos if repo.repo_id == MODEL
        for rev in repo.revisions for ref in rev.refs
    }  # fmt: skip
    records = verified_records(wiki_dir)
    steps = tuple(sorted(steps)) or STEPS
    last = steps[-1]
    docs = [json.loads(line)["text"] for line in corpus.read_text().splitlines()[-200:]]
    done = _done_steps(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    units = {}
    for record in records:
        data = {k: v for k, v in record.items() if not k.startswith("_")}
        unit = submission_unit(AuditRecord.model_validate(data).submission)
        if not isinstance(unit, NeuronUnit):
            raise click.ClickException(f"{record['_slug']} is not an MLP neuron pole")
        units[record["_slug"]] = unit

    def peaks(runner, texts):
        """Each pole's peak strength on each window, from one cached pass per window.

        Args:
            runner: The model at one checkpoint.
            texts: The windows.
        """
        layers = sorted({u.ident.layer for u in units.values()})
        result = {s: np.zeros(len(texts)) for s in units}
        for w, text in enumerate(texts):
            _, cache = runner.run_with_cache(text, layers)
            for slug, unit in units.items():
                act = cache[unit.ident.layer][0, :, unit.ident.neuron_idx]
                strength = pole_strength(act, unit.ident.pole)[int(unit.skip_first) :]
                result[slug][w] = float(strength.max()) if strength.numel() else 0.0
        return result

    final = _load_runner(MODEL, device, "float32", f"step{last}")
    texts = cut_windows(final, docs, window_tokens)[:windows]
    final_peaks = peaks(final, texts)
    for slug in list(units)[:: max(1, len(units) // 5)]:  # the fast path against the review's
        unit = units[slug]
        slow = [peak_strength(final, unit, t) or 0.0 for t in texts[:20]]
        if not np.allclose(slow, final_peaks[slug][:20], atol=1e-4):
            raise click.ClickException(f"{slug}: the cached peaks differ from peak_strength")
    top = {s: np.argsort(-p, kind="stable")[:TOP] for s, p in final_peaks.items()}
    if not done:
        head = [
            {"table": "selection", "date": f"{datetime.now(UTC):%Y-%m-%d}",
             "poles": len(records), "windows": len(texts), "steps": list(steps), "top": TOP},
            *({"table": "top", "slug": s, "windows": [int(i) for i in t]}
              for s, t in top.items()),
        ]  # fmt: skip
        out.write_text("".join(json.dumps(r) + "\n" for r in head))
    del final
    click.echo(f"{len(records)} poles, {len(texts)} windows, {len(steps) - len(done)} steps to go")

    for step in steps:
        if step in done:
            continue
        runner = _load_runner(MODEL, device, "float32", f"step{step}")
        got = peaks(runner, texts)
        rows = [
            {"table": "pole", "slug": s, "step": step,
             "top": round(float(p[top[s]].mean()), 6), "mean": round(float(p.mean()), 6)}
            for s, p in got.items()
        ]  # fmt: skip
        rows.append({"table": "loss", "step": step, "loss": round(window_loss(runner, texts), 6)})
        with out.open("a") as handle:
            handle.write("".join(json.dumps(r) + "\n" for r in rows))
        del runner
        _drop_checkpoint(f"step{step}", keep)
        click.echo(f"step {step}: loss {rows[-1]['loss']:.4f}")


def load_series(
    path: Path, kind: str = "top", start: int = 0
) -> tuple[list[str], list[int], np.ndarray, np.ndarray]:
    """The poles, steps, series and loss in a ``measure`` file.

    Args:
        path: The file that ``measure`` wrote.
        kind: Which series, one of :data:`SERIES`.
        start: The first step to keep. The steps before it are left out.

    Returns:
        The slugs, the steps, the series (poles × steps) and the loss at each step.
    """
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    steps = sorted({r["step"] for r in rows if r["table"] == "loss" and r["step"] >= start})
    slugs = [r["slug"] for r in rows if r["table"] == "top"]
    value = {(r["slug"], r["step"]): r[kind] for r in rows if r["table"] == "pole"}
    loss = {r["step"]: r["loss"] for r in rows if r["table"] == "loss"}
    series = np.array([[value[s, t] for t in steps] for s in slugs])
    return slugs, steps, series, np.array([loss[t] for t in steps])


def analyse_series(
    slugs: list[str],
    series: np.ndarray,
    loss: np.ndarray,
    draws: int,
    cache: Path | None = None,
    jobs: int = 1,
) -> tuple[list[dict], dict]:
    """The Granger rows for one kind of series, and the tested arrays for later use.

    Args:
        slugs: Pole slugs, one per row of ``series``.
        series: Levels, poles × steps.
        loss: Loss at each step.
        draws: Draws for each null; 0 for none.
        cache: JSONL file of finished null draws; see :func:`null_counts`.
        jobs: Number of processes that run the null draws.

    Returns:
        The summary rows, and a dict with the kept slugs, the p-values and the discoveries.
    """
    diff = np.diff(series, axis=1)
    keep = [i for i in range(len(slugs)) if diff[i].std() > 0]
    dropped = [slugs[i] for i in range(len(slugs)) if i not in keep]
    slugs = [slugs[i] for i in keep]
    diff, levels = diff[keep], series[keep]
    n = diff.shape[1]
    crit = adf_critical(n)
    adf_diff = [adf_stat(row) for row in diff]
    adf_level = [adf_stat(row) for row in levels]
    d_loss = np.diff(loss)
    adf_loss = adf_stat(d_loss)

    pvalues, lags = granger_matrix(diff)
    found = bh(pvalues)
    by_loss, _ = granger_matrix(diff, [d_loss[None, :]] * len(slugs))
    by_mean, _ = granger_matrix(diff, mean_of_others(diff))
    both = [np.concatenate([d_loss[None, :], g]) for g in mean_of_others(diff)]
    by_both, _ = granger_matrix(diff, both)
    pairs = len(slugs) * (len(slugs) - 1)
    rows = [
        {"table": "stationarity", "poles": len(slugs), "dropped": dropped, "points": n,
         "critical": round(crit, 4),
         "levels_stationary": int(sum(a < crit for a in adf_level)),
         "diffs_stationary": int(sum(a < crit for a in adf_diff)),
         "loss_diff_stat": round(adf_loss, 4)},
        {"table": "granger", "pairs": pairs, "fdr": FDR, "max_lag": MAX_LAG,
         "raw_05": int((pvalues < 0.05).sum()), "links": int(found.sum()),
         "lags": {str(p): int(((lags == p) & found).sum()) for p in range(1, MAX_LAG + 1)},
         "given_loss": int(bh(by_loss).sum()), "given_mean": int(bh(by_mean).sum()),
         "given_both": int(bh(by_both).sum()),
         "kept_given_both": int((bh(by_both) & found).sum())},
    ]  # fmt: skip
    rows += null_rows(diff, int(found.sum()), draws, cache, jobs)
    return rows, {"slugs": slugs, "pvalues": pvalues, "found": found, "lags": lags,
                  "by_both": by_both, "kept": bh(by_both)}  # fmt: skip


def null_rows(
    diff: np.ndarray, observed: int, draws: int, cache: Path | None = None, jobs: int = 1
) -> list[dict]:
    """One row for each null: its counts of links against the ``observed`` count.

    Args:
        diff: Stationary series, shape (m, n).
        observed: Links that the real series give.
        draws: Draws for each null; 0 gives no rows.
        cache: JSONL file of finished null draws; see :func:`null_counts`.
        jobs: Number of processes that run the null draws.
    """
    rows = []
    for kind in ("shift", "shuffle") if draws else ():
        counts = null_counts(diff, kind, draws, cache=cache, jobs=jobs)
        rows.append({
            "table": "null", "kind": kind, "draws": draws, "observed": observed,
            "mean": round(float(np.mean(counts)), 3), "p95": float(np.percentile(counts, 95)),
            "max": int(max(counts)),
            "p_value": round((sum(c >= observed for c in counts) + 1) / (draws + 1), 4),
            "counts": counts,
        })  # fmt: skip
    return rows


def structure_rows(tested: dict, cos: dict, draws: int, key: str = "found") -> list[dict]:
    """The layer order and the wiring of the links, against all the pairs.

    ``by_layer[i][j]`` is ``[pairs, links]`` for the causes in layer i and the effects in
    layer j.

    Args:
        tested: The dict that :func:`analyse_series` returns.
        cos: Direct-path cosines from :func:`wiring`, by index into ``tested["slugs"]``.
        draws: Permutations for the order test and the wiring test.
        key: ``"found"`` for the links of the plain test, or ``"kept"`` for the links that
            the test conditioned on the loss and on the other poles finds.
    """
    slugs, found = tested["slugs"], tested[key]
    layer = [pole_parts(s)[0] for s in slugs]
    m = len(slugs)
    cells = [(a, b) for a in range(m) for b in range(m) if a != b]

    def share(pairs):
        """The number of ``pairs`` that point up the layers, down them, and in one layer.

        Args:
            pairs: ``(cause, effect)`` index pairs.
        """
        up = sum(layer[a] < layer[b] for a, b in pairs)
        down = sum(layer[a] > layer[b] for a, b in pairs)
        return {"up": up, "down": down, "same": len(pairs) - up - down}

    links = [(a, b) for a, b in cells if found[a, b]]
    linked = np.array([abs(c) for (a, b), c in cos.items() if found[a, b]])
    unlinked = np.array([abs(c) for (a, b), c in cos.items() if not found[a, b]])
    depth = max(layer) + 1
    by_layer = [[[0, 0] for _ in range(depth)] for _ in range(depth)]  # [cause][effect]
    for a, b in cells:
        by_layer[layer[a]][layer[b]][0] += 1
        by_layer[layer[a]][layer[b]][1] += int(found[a, b])
    row = {"table": "structure", "links_from": key, "all": share(cells),
           "links": share(links), "order_p": round(order_p(layer, links, draws), 4),
           "by_layer": by_layer, "wired_pairs": len(cos),
           "wired_links": int(linked.size)}  # fmt: skip
    if linked.size and unlinked.size:
        row |= {"cos_linked": round(float(linked.mean()), 4),
                "cos_unlinked": round(float(unlinked.mean()), 4),
                "cos_p": round(permutation_p(linked, unlinked, draws), 4)}  # fmt: skip
    return [row]


def link_rows(tested: dict, cos: dict) -> list[dict]:
    """One row per BH link, with its p-value, lag, wiring and the conditioned p-value.

    Args:
        tested: The dict that :func:`analyse_series` returns.
        cos: Direct-path cosines from :func:`wiring`.
    """
    slugs, p = tested["slugs"], tested["pvalues"]
    kept = bh(tested["by_both"])
    rows = []
    for a, b in zip(*np.nonzero(tested["found"]), strict=True):
        rows.append({
            "table": "link", "cause": slugs[a], "effect": slugs[b],
            "p": float(f"{p[a, b]:.3e}"), "lag": int(tested["lags"][a, b]),
            "p_given_both": float(f"{tested['by_both'][a, b]:.3e}"),
            "kept_given_both": bool(kept[a, b]),
            "cos": None if (a, b) not in cos else round(cos[a, b], 4),
        })  # fmt: skip
    return sorted(rows, key=lambda r: r["p"])


@cli.command()
@click.option("--series", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              required=True)  # fmt: skip
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--draws", default=NULL_DRAWS, show_default=True, help="Draws for each null.")
@click.option("--no-wiring", is_flag=True, help="Skip the wiring, which loads the model.")
@click.option(
    "--from-step",
    default=0,
    show_default=True,
    help="Leave out the steps before this one, such as those before the loss settles.",
)
@click.option(
    "--permutations",
    default=PERMUTATIONS,
    show_default=True,
    help="Permutations for the layer-order test and the wiring test.",
)
@click.option("--jobs", default=1, show_default=True, help="Processes for the null draws.")
def analyse(series, out, draws, no_wiring, from_step, permutations, jobs):  # pragma: no cover
    """Write the Granger tests, the nulls and the structure of the links to ``--out``.

    Args:
        series: The file that ``measure`` wrote.
        out: JSONL file path to write the result rows to.
        draws: Draws for each null.
        no_wiring: Skip the comparison with the wiring.
        from_step: First step to keep.
        permutations: Permutations for the layer-order test and the wiring test.
        jobs: Processes for the null draws. The finished draws go to ``<out>.draws.jsonl``,
            so that a run that stops can start again where it stopped.
    """
    cache = out.with_suffix(".draws.jsonl")
    rows = []
    tested = {}
    for kind in SERIES:
        slugs, steps, values, loss = load_series(series, kind, from_step)
        got, tested[kind] = analyse_series(
            slugs, values, loss, draws if kind == "top" else 0, cache, jobs
        )
        rows += [{"series": kind, **r} for r in got]
        click.echo(f"{kind}: {got[1]['links']} links of {got[1]['pairs']} pairs")
    rows.insert(0, {"table": "setup", "steps": [steps[0], steps[-1], len(steps)],
                    "draws": draws, "permutations": permutations, "seed": SEED,
                    "top": TOP})  # fmt: skip
    rows += [
        {"table": "series", "step": t, "loss": float(x)} for t, x in zip(steps, loss, strict=True)
    ]
    main = tested["top"]
    cos = {}
    if not no_wiring:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(MODEL, revision=f"step{steps[-1]}")
        layers = model.gpt_neox.layers
        w_in = {i: b.mlp.dense_h_to_4h.weight.detach().numpy() for i, b in enumerate(layers)}
        w_out = {i: b.mlp.dense_4h_to_h.weight.detach().numpy() for i, b in enumerate(layers)}
        cos = wiring(main["slugs"], w_in, w_out)
        for key in ("found", "kept"):
            rows += [{"series": "top", **r} for r in structure_rows(main, cos, permutations, key)]
    rows += [{"series": "top", **r} for r in link_rows(main, cos)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    click.echo(f"wrote {len(rows)} rows → {out}")


if __name__ == "__main__":
    cli()
