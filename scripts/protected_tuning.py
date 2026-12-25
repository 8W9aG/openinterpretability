"""Does a fine-tune keep more VERIFIED explanations if it avoids the poles' input rows (#6891)?

The script runs the SST-2 stage of ``sequential_tuning.py`` on Qwen2.5-0.5B, several times
from the same weights. Each run is one *arm* and one seed:

- ``plain``: the stage as it is.
- ``projected``: before each step, the gradient of each VERIFIED pole's gate and up input
  rows loses one part. That part lies along the pole's activation gradients (``protect.py``).
- ``projected_half``: the same for one half of the poles, fixed by a hash of the slug. The
  other half is the held-out set of the keep share.
- ``random``: the same projection for as many random neurons from the same layers, each
  with the contexts of the pole that it stands in for.
- ``output``: the projection of the same rows off the model's own output gradient. It
  uses a sample of the poles' contexts (Orthogonal Gradient Descent).

After each run it writes the stage's measures and one ``pole`` row for each VERIFIED pole.
It skips a (seed, arm) pair that the results file already holds.

    uv run python scripts/protected_tuning.py --out papers/protected-tuning/results.jsonl
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sequential_tuning import (  # noqa: E402
    ACCUMULATE,
    BATCH,
    EPOCHS,
    LR,
    _free,
    binomial_p,
    by_layer,
    columns,
    measure_stage,
    pole_rows,
    progress,
    task_data,
)

from openinterpretability.interference.keep import (  # noqa: E402
    sample_windows,
    verified_records,
)
from openinterpretability.interference.protect import (  # noqa: E402
    MATRICES,
    activation_protection,
    contexts,
    in_half,
    matched_random,
    output_protection,
    steps_to_target,
    trailing_mean,
)
from openinterpretability.interference.tuning import (  # noqa: E402
    ARC,
    TASKS,
    load_rows,
    train_stage,
)

BASE = "Qwen/Qwen2.5-0.5B"
ARMS = ("plain", "projected", "projected_half", "random", "output")
RANK = 8  # directions kept for each protected row
MAX_TOKENS = 8  # tokens read from one context of a pole
WINDOW = 50  # steps in the trailing mean of the training loss
OUTPUT_TEXTS = 128  # contexts for the output gradients
TASK = TASKS[0]  # SST-2


def pole_specs(records: list, only=None) -> list[tuple[int, int, str, list[str]]]:
    """``(layer, neuron, pole, contexts)`` for each record.

    Args:
        records: The VERIFIED records.
        only: A predicate on the slug, or None for every record.
    """
    out = []
    for r in records:
        ident = r.submission.identifier
        if only is None or only(ident.slug):
            out.append((ident.layer, ident.neuron_idx, ident.pole, contexts(r)))
    return out


def build_protections(model, tokenizer, records: list, device: str, width: int) -> dict:
    """The protection of each arm that has one, from the base weights.

    Args:
        model: The base model.
        tokenizer: Its tokenizer.
        records: The VERIFIED records.
        device: The device of the model.
        width: The neurons in a layer.

    Returns:
        ``{arm: Protection}`` for ``projected``, ``projected_half``, ``random`` and ``output``.
    """
    everyone = pole_specs(records)
    half = pole_specs(records, in_half)
    random_poles = matched_random(everyone, width, 0)
    out = {
        arm: activation_protection(model, tokenizer, poles, RANK, device, MAX_TOKENS)
        for arm, poles in (("projected", everyone), ("projected_half", half),
                           ("random", random_poles))
    }  # fmt: skip
    rows: dict[tuple[int, str], list[int]] = {}
    for layer, neuron, _, _ in everyone:
        for matrix in MATRICES:
            rows.setdefault((layer, matrix), []).append(neuron)
    pool = sorted({t for *_, texts in everyone for t in texts})
    texts = random.Random(0).sample(pool, min(OUTPUT_TEXTS, len(pool)))
    out["output"] = output_protection(model, tokenizer, texts, rows, RANK, device)
    return out


def run_arm(
    runner, saved: dict, arm: str, seed: int, protection, run: dict
) -> tuple[dict, list[float], list[dict]]:
    """Restore the base weights, train the SST-2 stage under ``arm``, and measure it.

    Args:
        runner: The model runner, changed in place.
        saved: The base weights, on the CPU.
        arm: The arm.
        seed: The seed of the draw and order of the training pairs.
        protection: The arm's :class:`Protection`, or None.
        run: The fixed inputs: ``data``, ``arc``, ``device``, ``started``, ``records``,
            ``batches``, ``layers`` and the base model's ``base`` columns.

    Returns:
        The ``stage`` row, the stage's per-step losses and its ``pole`` rows.
    """
    device, started = run["device"], run["started"]
    runner.model.load_state_dict(saved)
    pairs = task_data(run["count"], seed)[TASK.name]
    layers = runner.model.model.layers
    before = (lambda: protection.project(layers)) if protection else (lambda: None)
    losses = train_stage(runner.model, runner.tokenizer, pairs["train"], device=device,
                         epochs=EPOCHS, lr=LR, batch=BATCH, accumulate=ACCUMULATE,
                         seed=seed + 1, before_step=before,
                         progress=lambda m: progress(f"{arm}/{seed}: {m}", started))  # fmt: skip
    _free(device)
    row = {"table": "stage", "arm": arm, "seed": seed, "task": TASK.name,
           "protected_rows": protection.count if protection else 0,
           "train_loss_last": round(trailing_mean(losses, WINDOW), 4), "steps": len(losses),
           **measure_stage(runner, {TASK.name: pairs}, run["arc"], device)}  # fmt: skip
    now = columns(runner, run["batches"], run["layers"])
    poles = pole_rows(runner, run["records"], run["base"], now, arm, 1, started)
    for p in poles:
        p["seed"] = seed
    return row, losses, poles


def mcnemar(rows: list[dict], a: str, b: str, seed: int | None, slugs: set[str]) -> dict:
    """The paired comparison of two arms' keep outcomes, over ``slugs``.

    Args:
        rows: Every ``pole`` row.
        a: The first arm (the projected one).
        b: The arm that it is compared with.
        seed: One seed, or None for all seeds pooled.
        slugs: The poles to count.

    Returns:
        The poles that keep in ``a`` only and in ``b`` only, and the exact two-sided p.
    """
    at = {(r["arm"], r["seed"], r["slug"]): r["keeps"] for r in rows
          if r["slug"] in slugs and (seed is None or r["seed"] == seed)}  # fmt: skip
    keys = {(s, x) for _, s, x in at}
    only_a = sum(at[(a, s, x)] and not at[(b, s, x)] for s, x in keys)
    only_b = sum(at[(b, s, x)] and not at[(a, s, x)] for s, x in keys)
    p = binomial_p(only_a, only_a + only_b)
    return {"only_a": only_a, "only_b": only_b, "p": float(f"{p:.3g}")}


def analysis(  # long-function: one ordered pass over the arms
    rows: list[dict], losses: dict, reproduced: set[str], half: set[str]
) -> list[dict]:
    """The ``keep`` and ``compare`` rows of the paper.

    Args:
        rows: Every ``pole`` row.
        losses: The per-step losses, ``{"arm/seed": [...]}``.
        reproduced: The poles that keep before the stage.
        half: The slugs in the protected half.

    Returns:
        A ``keep`` row for each arm and seed and set of poles (``all``, ``protected`` and
        ``held_out``, the last two for the half), and a ``compare`` row for each projected
        arm against each other arm, for each seed and pooled.
    """
    out = []
    sets = {"all": reproduced, "protected": reproduced & half, "held_out": reproduced - half}
    seeds = sorted({r["seed"] for r in rows})
    for arm in ARMS:
        for seed in seeds:
            for name, slugs in sets.items():
                got = [r for r in rows if r["arm"] == arm and r["seed"] == seed
                       and r["slug"] in slugs]  # fmt: skip
                out.append(
                    {
                        "table": "keep",
                        "arm": arm,
                        "seed": seed,
                        "poles": name,
                        "n": len(got),
                        "keeps": sum(r["keeps"] for r in got),
                    }
                )
    for a in ("projected", "projected_half"):
        for b in ARMS:
            if b == a:
                continue
            for name, slugs in sets.items():
                for seed in (*seeds, None):
                    out.append(
                        {
                            "table": "compare",
                            "a": a,
                            "b": b,
                            "poles": name,
                            "seed": seed,
                            **mcnemar(rows, a, b, seed, slugs),
                        }
                    )
    for seed in seeds:
        target = trailing_mean(losses[f"plain/{seed}"], WINDOW)
        for arm in ARMS:
            out.append(
                {
                    "table": "speed",
                    "arm": arm,
                    "seed": seed,
                    "target": round(target, 4),
                    "steps": steps_to_target(losses[f"{arm}/{seed}"], target, WINDOW),
                }
            )
    return out


def write(path: Path, rows: list[dict]) -> None:
    """Write ``rows`` to ``path`` as JSON Lines.

    Args:
        path: The file.
        rows: The rows.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@click.command()
@click.option("--wiki-dir", default="wiki", type=click.Path(file_okay=False, path_type=Path))
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="cuda", show_default=True)
@click.option("--corpus", default="corpus.jsonl", show_default=True)
@click.option("--train", "count", default=2_000, show_default=True, help="Pairs per stage.")
@click.option("--seeds", default="0,1,2", show_default=True)
@click.option("--limit", type=int, default=None, help="Read only the first N poles: a timing test.")
@click.option("--arc-limit", type=int, default=None)
def main(  # long-function: one ordered run
    wiki_dir: Path,
    out: Path,
    device: str,
    corpus: str,
    count: int,
    seeds: str,
    limit: int | None,
    arc_limit: int | None,
) -> None:
    """Run every arm for every seed, and write the rows and their analysis.

    Args:
        wiki_dir: The registry's wiki.
        out: The JSON Lines file to write. A run that stops can go on from it.
        device: The device of the model.
        corpus: The corpus of the keep test's sample.
        count: The training pairs of the stage.
        seeds: The seeds, separated by commas.
        limit: Read only this many poles, or every pole when None.
        arc_limit: Score only this many ARC items, or all of them when None.
    """
    from openinterpretability.cli import _load_runner

    started = time.monotonic()
    records = verified_records(wiki_dir, BASE)[:limit]
    runner = _load_runner(BASE, device, "float32", None)
    layers = by_layer(records)
    batches = sample_windows(runner.tokenizer, corpus=corpus)
    run = {"count": count, "arc": load_rows(ARC, "heldout")[:arc_limit], "device": device,
           "started": started, "records": records, "batches": batches, "layers": layers,
           "base": columns(runner, batches, layers)}  # fmt: skip
    progress(f"{len(records)} poles, base sample read", started)
    saved = {k: v.detach().cpu().clone() for k, v in runner.model.state_dict().items()}
    width = runner.model.config.intermediate_size
    protections = build_protections(runner.model, runner.tokenizer, records, device, width)
    progress(
        "protections built: " + ", ".join(f"{a} {p.count} rows" for a, p in protections.items()),
        started,
    )
    rows = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    stages = [r for r in rows if r["table"] == "stage"]
    losses = {r["key"]: r["losses"] for r in rows if r["table"] == "losses"}
    poles = [r for r in rows if r["table"] == "pole"]
    done = {(r["arm"], r["seed"]) for r in stages}
    for seed in (int(s) for s in seeds.split(",")):
        for arm in ARMS:
            if (arm, seed) in done:
                continue
            row, got_losses, got = run_arm(runner, saved, arm, seed, protections.get(arm), run)
            stages.append(row)
            poles += got
            losses[f"{arm}/{seed}"] = got_losses
            kept = sum(p["keeps"] for p in got)
            progress(f"{arm}/{seed}: {kept}/{len(got)} keep, ARC {row['arc_accuracy']}", started)
            keep_losses = [{"table": "losses", "key": k, "losses": v} for k, v in losses.items()]
            write(out, [*stages, *keep_losses, *poles])
    runner.model.load_state_dict(saved)
    keeps0 = {p["slug"] for p in run_base_keeps(runner, run)}
    half = {p["slug"] for p in poles if in_half(p["slug"])}
    final = [*stages, *[{"table": "losses", "key": k, "losses": v} for k, v in losses.items()],
             *analysis(poles, losses, keeps0, half), *poles]  # fmt: skip
    write(out, final)
    click.echo(json.dumps({"poles": len(records), "reproduced": len(keeps0)}))


def run_base_keeps(runner, run: dict) -> list[dict]:
    """The ``pole`` rows of the unchanged base model that keep, so the share counts only these.

    Args:
        runner: The base model.
        run: The fixed inputs of :func:`run_arm`.
    """
    rows = pole_rows(runner, run["records"], run["base"], run["base"], "base", 0, run["started"])
    return [r for r in rows if r["keeps"]]


if __name__ == "__main__":
    main()
