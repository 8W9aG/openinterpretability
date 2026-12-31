"""Test whether the detection judge's answer depends on the order of its windows (#7084).

The detection judge reads about 50 held-out windows in one prompt, in an order that the
score's seed sets. This script judges the same windows with the same explanation in
several orders, and measures how much the answers and the balanced accuracy change.

* ``sample`` draws records from the rescore pilot's sample, half VERIFIED, and writes
  ``docs/analyses/judge-order-sample.jsonl``.
* ``emit`` writes one detection prompt per record and order under ``exchange/judge-order/``.
  The windows and labels come from each record's stored scores, so no model runs.
* One ``explanation-judge`` subagent answers each prompt (outside this script).
* ``collect`` maps each answer back to the stored windows, and writes one row per record
  and order to ``docs/analyses/judge-order.jsonl``.
* ``report`` writes ``docs/analyses/judge-order.json``. It reads only files in git.

    uv run python scripts/judge_order.py sample
    uv run python scripts/judge_order.py emit
    uv run python scripts/judge_order.py collect --judge claude-haiku-5-5
    uv run python scripts/judge_order.py report
"""

from __future__ import annotations

import json
import random
import statistics
from itertools import combinations
from pathlib import Path

import click

from openinterpretability.builder.registry.standing import SCORE_MARGIN

PILOT = Path("docs/analyses/rescore-pilot-sample.jsonl")
SAMPLE = Path("docs/analyses/judge-order-sample.jsonl")
ROWS = Path("docs/analyses/judge-order.jsonl")
REPORT = Path("docs/analyses/judge-order.json")
WORK = Path("exchange/judge-order")
SEED = 7084
PER_ARM = 10
ORDERS = ("stored", "repeat", "reversed", "shuffle-1", "shuffle-2")
"""The judged orders. ``repeat`` is the stored order again: it measures the judge's noise."""
MOVED = tuple(o for o in ORDERS if o != "repeat")
"""The orders that differ, or may differ, from each other in where each window stands."""
FIFTHS = 5
BOOTSTRAP = 2000


def permutation(order: str, count: int, slug: str) -> list[int]:
    """The stored-window index shown at each place of the prompt, for ``order``.

    Args:
        order: One of :data:`ORDERS`.
        count: The number of windows.
        slug: The unit's slug. It seeds the shuffles, so each unit has its own.

    Returns:
        A permutation of ``range(count)``. Place ``i`` of the prompt shows window ``out[i]``.

    Examples:
        >>> permutation("reversed", 3, "u")
        [2, 1, 0]
        >>> permutation("repeat", 3, "u")
        [0, 1, 2]
    """
    out = list(range(count))
    if order in ("stored", "repeat"):
        return out
    if order == "reversed":
        return out[::-1]
    if order not in ORDERS:
        raise ValueError(f"unknown order {order!r}")
    random.Random(f"{SEED}:{slug}:{order}").shuffle(out)
    return out


def unshuffle(active: list[int], perm: list[int]) -> list[bool]:
    """The judge's answer for each stored window, from the 1-based places it listed.

    Args:
        active: The 1-based places that the judge listed as active.
        perm: The permutation that the prompt used (:func:`permutation`).

    Returns:
        One answer per stored window, in stored order.

    Examples:
        >>> unshuffle([1], [2, 0, 1])
        [False, False, True]
    """
    from openinterpretability.agents.judge import answered

    by_place = answered(active, len(perm), "detection")
    out = [False] * len(perm)
    for place, index in enumerate(perm):
        out[index] = by_place[place]
    return out


def balanced(answers: list[bool], labels: list[bool]) -> float:
    """The balanced accuracy of ``answers`` against ``labels``.

    Args:
        answers: The judge's answer for each window.
        labels: The measured label of each window. Both classes must occur.

    Examples:
        >>> balanced([True, False, False, False], [True, True, False, False])
        0.75
    """
    pos = [a for a, y in zip(answers, labels, strict=True) if y]
    neg = [not a for a, y in zip(answers, labels, strict=True) if not y]
    return (sum(pos) / len(pos) + sum(neg) / len(neg)) / 2


def flip_share(a: list[bool], b: list[bool]) -> float:
    """The share of windows on which two answers differ.

    Args:
        a: One judgment's answer for each stored window.
        b: Another judgment's answer for the same windows.

    Examples:
        >>> flip_share([True, False], [True, True])
        0.5
    """
    return sum(x != y for x, y in zip(a, b, strict=True)) / len(a)


def unit_stats(rows: list[dict]) -> dict:
    """The order effect for one unit, from its rows (one per order).

    Args:
        rows: The unit's rows from :data:`ROWS`, one for each of :data:`ORDERS`.

    Returns:
        ``ba`` per order; ``range`` of the balanced accuracy over :data:`MOVED`; ``order_sd``,
        its standard deviation; ``order_gap``, the mean absolute gap over pairs of
        :data:`MOVED`; ``pairs_at_margin``, the share of those pairs whose gap is
        :data:`SCORE_MARGIN` or more; ``repeat_gap``, |stored − repeat|; ``order_flips`` and
        ``repeat_flips``, the same for the share of changed answers; ``marked``, the mean
        share of windows marked active; and
        ``residual_by_fifth``, the mean of (answer − the window's mean answer) at each fifth
        of the prompt, over all orders.
    """
    by = {r["order"]: r for r in rows}
    labels = by["stored"]["labels"]
    ba = {o: balanced(by[o]["answers"], labels) for o in ORDERS}
    pairs = list(combinations(MOVED, 2))
    count = len(labels)
    # A window's residual is its answer minus its mean answer over every prompt. So a
    # window that is easy to mark doesn't count as an effect of its place.
    mean_answer = [statistics.fmean(by[o]["answers"][i] for o in ORDERS) for i in range(count)]
    sums, counts = [0.0] * FIFTHS, [0] * FIFTHS
    for o in ORDERS:
        for place, index in enumerate(by[o]["permutation"]):
            fifth = place * FIFTHS // count
            sums[fifth] += by[o]["answers"][index] - mean_answer[index]
            counts[fifth] += 1
    return {
        "slug": by["stored"]["slug"],
        "status": by["stored"]["status"],
        "windows": count,
        "ba": ba,
        "range": max(ba[o] for o in MOVED) - min(ba[o] for o in MOVED),
        "order_sd": statistics.stdev(ba[o] for o in MOVED),
        "pairs_at_margin": statistics.fmean(
            float(abs(ba[a] - ba[b]) >= SCORE_MARGIN - 1e-9) for a, b in pairs
        ),
        "order_gap": statistics.fmean(abs(ba[a] - ba[b]) for a, b in pairs),
        "repeat_gap": abs(ba["stored"] - ba["repeat"]),
        "order_flips": statistics.fmean(
            flip_share(by[a]["answers"], by[b]["answers"]) for a, b in pairs
        ),
        "repeat_flips": flip_share(by["stored"]["answers"], by["repeat"]["answers"]),
        "marked": statistics.fmean(sum(by[o]["answers"]) / count for o in ORDERS),
        "residual_by_fifth": [s / c if c else 0.0 for s, c in zip(sums, counts, strict=True)],
    }


def interval(units: list[dict], value, seed: int = SEED) -> dict:
    """The mean of ``value`` over units, with a 95% bootstrap interval over units.

    Args:
        units: Per-unit statistics from :func:`unit_stats`.
        value: A function from one unit's statistics to a number.
        seed: The bootstrap's random seed.

    Examples:
        >>> interval([{"x": 1.0}, {"x": 1.0}], lambda u: u["x"])
        {'mean': 1.0, 'low': 1.0, 'high': 1.0}
    """
    rng, values = random.Random(seed), [value(u) for u in units]
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(BOOTSTRAP))
    return {
        "mean": round(statistics.fmean(values), 4),
        "low": round(means[int(0.025 * BOOTSTRAP)], 4),
        "high": round(means[int(0.975 * BOOTSTRAP) - 1], 4),
    }


def summarise(rows: list[dict]) -> dict:
    """The report: per-unit statistics and their means with intervals.

    Args:
        rows: Every row of :data:`ROWS`.
    """
    slugs = sorted({r["slug"] for r in rows})
    units = [unit_stats([r for r in rows if r["slug"] == s]) for s in slugs]
    keys = ("order_gap", "repeat_gap", "range", "order_sd", "pairs_at_margin")
    keys += ("order_flips", "repeat_flips")
    summary = {k: interval(units, lambda u, k=k: u[k]) for k in keys}
    summary["order_minus_repeat_gap"] = interval(units, lambda u: u["order_gap"] - u["repeat_gap"])
    summary["range_at_margin"] = interval(units, lambda u: float(u["range"] >= SCORE_MARGIN - 1e-9))
    summary["repeat_at_margin"] = interval(
        units, lambda u: float(u["repeat_gap"] >= SCORE_MARGIN - 1e-9)
    )
    summary["residual_by_fifth"] = [
        interval(units, lambda u, f=f: u["residual_by_fifth"][f]) for f in range(FIFTHS)
    ]
    summary["first_minus_last_fifth"] = interval(
        units, lambda u: u["residual_by_fifth"][0] - u["residual_by_fifth"][-1]
    )
    summary["ba_by_order"] = {o: interval(units, lambda u, o=o: u["ba"][o]) for o in ORDERS}
    return {"margin": SCORE_MARGIN, "units": len(units), "summary": summary, "per_unit": units}


def stored_scores(record: str):
    """The stored explanation scores and noun of ``record``, with evidence resolved.

    Args:
        record: The path of a registry record.

    Returns:
        ``(scores, noun)``, with ``scores`` ``None`` when the record holds no scores.
    """
    from openinterpretability.core.records.evidence import resolve
    from openinterpretability.core.schemas import AuditRecord

    data = resolve(json.loads(Path(record).read_text()))
    parsed = AuditRecord.model_validate_json(json.dumps(data))  # strict: parse from JSON
    return parsed.verdict.explanation_scores, parsed.submission.identifier.noun


@click.group()
def cli() -> None:
    """The window-order test of the detection judge (#7084)."""


@cli.command()
def sample() -> None:
    """Draw PER_ARM VERIFIED and PER_ARM other records with stored windows of both labels."""
    rows = [json.loads(line) for line in PILOT.read_text().splitlines()]
    rng, out = random.Random(SEED), []
    for verified in (True, False):
        arm = [r for r in rows if (r["status"] == "VERIFIED") == verified]
        rng.shuffle(arm)
        taken = 0
        for row in arm:
            scores, _ = stored_scores(row["record"])
            if scores is None or {w.label for w in scores.detection_windows} != {True, False}:
                continue  # backfilled scores aren't in the record; a score needs both labels
            out.append({k: row[k] for k in ("record", "slug", "status", "model")})
            taken += 1
            if taken == PER_ARM:
                break
    SAMPLE.write_text("".join(json.dumps(r) + "\n" for r in out))
    click.echo(f"Wrote {SAMPLE} ({len(out)} records)")


@cli.command()
def emit() -> None:
    """Write one detection prompt per sampled record and order."""
    from openinterpretability.agents.judge import DetectionAnswer, ExplanationJudge, TaskWindow

    for row in map(json.loads, SAMPLE.read_text().splitlines()):
        scores, noun = stored_scores(row["record"])
        windows = [TaskWindow(text=w.text, tokens=w.tokens) for w in scores.detection_windows]
        for order in ORDERS:
            perm = permutation(order, len(windows), row["slug"])
            out = WORK / row["slug"].replace("/", "--") / order
            out.mkdir(parents=True, exist_ok=True)
            text = ExplanationJudge.detection_prompt(
                scores.explanation, [windows[i] for i in perm], noun
            )
            answer = out / "score.detection.json"
            (out / "score.detection.prompt.md").write_text(
                ExplanationJudge.render_prompt(DetectionAnswer, text, answer)
            )
    click.echo(f"Wrote prompts under {WORK}")


@cli.command()
@click.option("--judge", required=True, help="The model ID that the judges reported.")
def collect(judge: str) -> None:
    """Map each answer back to stored order, and write one row per record and order.

    Args:
        judge: The model ID that the judges reported. Rows record it as ``external/<judge>``.
    """
    from openinterpretability.agents.judge import DetectionAnswer

    out = []
    for row in map(json.loads, SAMPLE.read_text().splitlines()):
        scores, _ = stored_scores(row["record"])
        labels = [w.label for w in scores.detection_windows]
        for order in ORDERS:
            perm = permutation(order, len(labels), row["slug"])
            path = WORK / row["slug"].replace("/", "--") / order / "score.detection.json"
            answer = DetectionAnswer.model_validate_json(path.read_text())
            out.append({
                "slug": row["slug"], "status": row["status"], "order": order,
                "judge": f"external/{judge}", "permutation": perm, "labels": labels,
                "answers": unshuffle(answer.active, perm),
            })  # fmt: skip
    ROWS.write_text("".join(json.dumps(r) + "\n" for r in out))
    click.echo(f"Wrote {ROWS} ({len(out)} rows)")


@cli.command()
def report() -> None:
    """Write the report from the rows in git."""
    rows = [json.loads(line) for line in ROWS.read_text().splitlines()]
    out = summarise(rows)
    units = out.pop("per_unit")
    text = json.dumps(out, indent=2)[:-2]  # one unit to a line keeps the file short
    lines = ",\n    ".join(json.dumps(u) for u in units)
    REPORT.write_text(f'{text},\n  "per_unit": [\n    {lines}\n  ]\n}}\n')
    click.echo(f"Wrote {REPORT}")


if __name__ == "__main__":
    cli()
