"""Calibrate Jev's disagreement ranking on stored reviews (issue #9221).

``measure --disagreements`` ranks the texts where a draft's claim and the unit disagree. The
claim's side is Jev's reading of the hypothesis. A stored review can test that.
It holds each probe's text, the reviewer's label (what the hypothesis predicts) and whether the
unit fired. A probe fails when the two differ, so a good ranking puts failed probes on top.
The control is the same probes in random order, with the measured activity known.

The submission's counterfactual pairs test the second part: does the claim, as Jev reads it,
predict which pairs change? No model runs, and nothing is written in ``wiki/``::

    uv run python scripts/disagreement_calibration.py \\
        --cache logs/disagreements.jsonl --out docs/analyses/disagreement-ranking.json

Jev's answers go to ``--cache``, so a second run calls Jev only for new records.
"""

from __future__ import annotations

import json
import random
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openinterpretability.agents import jev  # noqa: E402
from openinterpretability.core.identifiers import NeuronIdentifier  # noqa: E402
from openinterpretability.core.paths import DEFAULT_WIKI_DIR, experiments_dir  # noqa: E402
from openinterpretability.core.schemas import ReviewPolicy  # noqa: E402
from openinterpretability.harness.scoring.explanation_scores import auroc  # noqa: E402
from openinterpretability.measure_disagreements import (  # noqa: E402
    LISTED,
    measured_change,
    rank_disagreements,
)

THRESHOLDS = tuple(round(0.05 * i, 2) for i in range(1, 16))
TOPS = (1, 3, 5)  # the list lengths at which precision is reported
FOLDS = 5
RESAMPLES = 2000  # bootstrap draws of the units
SEED = 0
PROBE_KINDS = ("hard_negative", "positive_holdout")
LISTS = {"too_narrow": True, "too_broad": False}  # each list, and if its texts are active


def read_record(path: Path) -> dict | None:
    """Return a stored neuron review's claim, probes and pairs, or None for another record.

    Args:
        path: An archived experiment's JSON file.

    Returns:
        The claim, the unit's noun, each measured probe with ``label`` (what the reviewer
        says the claim predicts) and ``active`` (measured), and each measured pair.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    sub = raw.get("submission") or {}
    ident = sub.get("identifier") or {}
    if "verdict" not in raw or sub.get("claim", "detector") != "detector":
        return None
    if ident.get("kind", "mlp_neuron_pole") != "mlp_neuron_pole":
        return None
    probes = [
        {"text": t["prompt"], "label": t["expected_active"],
         "active": t["expected_active"] == t["passed"]}
        for t in raw["verdict"]["adversarial_test_results"]
        if t["kind"] in PROBE_KINDS and t["activation"] is not None
    ]  # fmt: skip
    pairs = [
        {"base": c["base_prompt"], "counterfactual": c["counterfactual_prompt"],
         "observed": c["observed_delta"]}
        for c in sub["counterfactuals"] if c.get("observed_delta") is not None
    ]  # fmt: skip
    if not probes:
        return None
    return {"claim": sub["natural_language_explanation"],
            "noun": NeuronIdentifier.model_validate(ident).noun,
            "probes": probes, "pairs": pairs}  # fmt: skip


def sample_records(root: Path, units: int, seed: int = SEED) -> dict[str, dict]:
    """Return the newest usable record of each of ``units`` units, drawn at random.

    Args:
        root: The folder of archived experiments.
        units: How many units to draw.
        seed: The draw's seed.

    Returns:
        Each record from :func:`read_record`, by its path relative to ``root``.
    """
    newest = {path.parent: path for path in sorted(root.rglob("*.json"))}  # names sort by time
    order = sorted(newest)
    random.Random(seed).shuffle(order)
    found: dict[str, dict] = {}
    for folder in order:
        if len(found) == units:
            break
        record = read_record(newest[folder])
        if record is not None:
            found[str(newest[folder].relative_to(root))] = record
    return found


def ask_record(record: dict) -> dict[str, list[float]]:
    """Return Jev's reading of the claim on each probe, and on both sides of each pair.

    Args:
        record: A record from :func:`read_record`.
    """
    sides = [p[side] for p in record["pairs"] for side in ("base", "counterfactual")]
    return {
        name: jev.predict_labels(record["claim"], texts, noun=record["noun"], agent="proposer")
        for name, texts in (("probes", [p["text"] for p in record["probes"]]), ("sides", sides))
    }


def balanced(scores: Sequence[float], labels: Sequence[bool], cutoff: float) -> float:
    """Return the balanced accuracy of ``score >= cutoff`` against ``labels``.

    Args:
        scores: The scores.
        labels: The true labels, with both classes present.
        cutoff: The cutoff.
    """
    pairs = list(zip(scores, labels, strict=True))
    hit = [s >= cutoff for s, y in pairs if y]
    quiet = [s < cutoff for s, y in pairs if not y]
    return (sum(hit) / len(hit) + sum(quiet) / len(quiet)) / 2


def cross_validate(units: Sequence[tuple[list[float], list[bool]]]) -> dict:
    """Choose a cutoff on the other folds' units, and score it on each fold's own.

    Args:
        units: For each unit, its scores and its true labels.

    Returns:
        The cutoff with the best balanced accuracy on all units, the cutoff that each fold
        chose, the mean held-out balanced accuracy, and the pooled AUROC.
    """

    def pool(rows: Sequence[tuple[list[float], list[bool]]]) -> tuple[list[float], list[bool]]:
        """Join the units' scores and labels.

        Args:
            rows: The units.
        """
        return [s for r in rows for s in r[0]], [y for r in rows for y in r[1]]

    def best(rows: Sequence[tuple[list[float], list[bool]]]) -> float:
        """Return the cutoff with the best balanced accuracy on ``rows``.

        Args:
            rows: The units.
        """
        scores, labels = pool(rows)
        return max(THRESHOLDS, key=lambda t: balanced(scores, labels, t))

    # Split by unit, so that no unit's probes both choose a cutoff and score it.
    chosen, held_out = [], []
    for fold in range(FOLDS):
        cutoff = best([u for i, u in enumerate(units) if i % FOLDS != fold])
        chosen.append(cutoff)
        held_out.append(balanced(*pool(units[fold::FOLDS]), cutoff))
    scores, labels = pool(units)
    return {
        "n": len(scores),
        "positive": sum(labels),
        "auroc": round(auroc(scores, labels) or 0.0, 4),
        "cutoff": best(units),
        "fold_cutoffs": chosen,
        "held_out_balanced_accuracy": round(sum(held_out) / FOLDS, 4),
    }


def top_counts(rows: list[dict], name: str, k: int) -> tuple[int, int, float]:
    """Return one unit's failed probes in the first ``k`` of a list, against random order.

    Args:
        rows: The unit's probes, with ``active``, ``label`` and ``claim_p``.
        name: ``too_narrow`` or ``too_broad``.
        k: The most probes to read from the list's top.

    Returns:
        ``(listed, failed, expected)``. ``expected`` is the number of failed probes in as many
        probes drawn at random from those with the list's measured activity.
    """
    active = LISTS[name]
    ranked = rank_disagreements(rows)[0 if active else 1][:k]
    pool = [r for r in rows if r["active"] == active]
    rate = sum(r["label"] != r["active"] for r in pool) / len(pool) if pool else 0.0
    return len(ranked), sum(r["label"] != r["active"] for r in ranked), rate * len(ranked)


def interval(units: list[tuple], statistic: Callable[[list[tuple]], float]) -> list[float]:
    """Return the 95% percentile bootstrap interval of ``statistic`` over the units.

    Args:
        units: One tuple of counts for each unit.
        statistic: The statistic of a list of units.
    """
    rng = random.Random(SEED)
    draws = sorted(statistic(rng.choices(units, k=len(units))) for _ in range(RESAMPLES))
    return [round(draws[int(q * RESAMPLES)], 4) for q in (0.025, 0.975)]


def precision(units: list[list[dict]], name: str, k: int) -> dict:
    """Return how many of a list's first ``k`` probes failed the review, over all units.

    Args:
        units: Each unit's probes.
        name: ``too_narrow`` or ``too_broad``.
        k: The most probes to read from each list's top.
    """
    counts = [c for rows in units if (c := top_counts(rows, name, k))[0]]
    # Only units with a listed text are left, so this is never zero for a list in use.
    listed = sum(c[0] for c in counts)

    def gain(sample: list[tuple]) -> float:
        """Return the list's precision minus the one in random order.

        Args:
            sample: The units' counts.
        """
        return sum(c[1] - c[2] for c in sample) / sum(c[0] for c in sample)

    return {
        "list": name,
        "top": k,
        "units": len(counts),
        "listed": listed,
        "precision": round(sum(c[1] for c in counts) / listed, 4),
        "random": round(sum(c[2] for c in counts) / listed, 4),
        "gain": round(gain(counts), 4),
        "gain_interval": interval(counts, gain),
    }


def recall(units: list[list[dict]], name: str) -> float:
    """Return the share of a list's failed probes that the shipped list shows.

    Args:
        units: Each unit's probes.
        name: ``too_narrow`` or ``too_broad``.
    """
    active = LISTS[name]
    failed = sum(r["active"] == active and r["label"] != r["active"] for u in units for r in u)
    return round(sum(top_counts(u, name, LISTED)[1] for u in units) / failed, 4)


def report(records: dict[str, dict], answers: dict[str, dict]) -> dict:
    """Return the calibration of both cutoffs and the precision of both lists.

    Args:
        records: The records from :func:`sample_records`.
        answers: Jev's answers for each record, from :func:`ask_record`.
    """
    policy = ReviewPolicy()
    units = [
        [p | {"claim_p": q} for p, q in zip(r["probes"], answers[key]["probes"], strict=True)]
        for key, r in records.items()
    ]
    pairs = []
    for key, record in records.items():
        sides = answers[key]["sides"]
        gaps = [abs(a - b) for a, b in zip(sides[::2], sides[1::2], strict=True)]
        pairs.append((gaps, [measured_change(p["observed"], policy) != 0 for p in record["pairs"]]))
    return {
        "units": len(units),
        "probes": sum(map(len, units)),
        "failed": sum(r["label"] != r["active"] for u in units for r in u),
        "claim": cross_validate([([r["claim_p"] for r in u], [r["label"] for r in u])
                                 for u in units]),
        "claim_threshold": jev.CLAIM_THRESHOLD,
        "lists": [precision(units, name, k) for name in LISTS for k in (*TOPS, LISTED)],
        "recall": {name: recall(units, name) for name in LISTS},
        "change": cross_validate(pairs),
        "change_threshold": jev.CHANGE_THRESHOLD,
    }  # fmt: skip


@click.command()
@click.option("--units", default=600, show_default=True, help="Units to draw at random.")
@click.option("--cache", type=click.Path(path_type=Path), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(units: int, cache: Path, out: Path) -> None:
    """Calibrate the disagreement ranking on the newest review of each drawn unit.

    Args:
        units: How many units to draw.
        cache: A JSONL file of Jev's answers by record, read and appended to.
        out: The JSON report to write.
    """
    records = sample_records(experiments_dir(DEFAULT_WIKI_DIR), units)
    lines = cache.read_text().splitlines() if cache.exists() else []
    answers = {row["key"]: row["answers"] for row in map(json.loads, lines)}
    todo = [key for key in records if key not in answers]
    with ThreadPoolExecutor(8) as pool, cache.open("a") as fh:
        for key, got in zip(todo, pool.map(lambda k: ask_record(records[k]), todo), strict=True):
            answers[key] = got
            fh.write(json.dumps({"key": key, "answers": got}) + "\n")
    result = report(records, answers)
    out.write_text(json.dumps(result, indent=1) + "\n")
    click.echo(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
