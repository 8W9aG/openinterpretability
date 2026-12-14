"""Review specificity and explanation precision by model size, from the records (#4226).

Measures 1 and 3 of papers/size-specificity/README.md. ``scripts/size_specificity.py``
measures 2. This script reads the experiment records in ``wiki/experiments/`` and needs no
model. Only randomly drawn neuron poles count, each one once:

* ``review``: the share of first experiments that are VERIFIED, and the share of their
  hard negatives that passed. There is one row for each model, and one for each model and
  relative-depth band.
* ``precision``: the detection precision, true-positive rate and false-positive rate on
  held-out windows, for each model. It counts the poles with a VERIFIED experiment that
  one judge scored. It also gives the share of the score's held-out windows on which the
  pole was active.

    uv run python scripts/size_specificity_records.py --out papers/size-specificity/results.jsonl
"""

from __future__ import annotations

import json
import operator
import random
import re
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent))

from native_vs_learned import wilson
from size_specificity import BANDS, BOOTSTRAP, BOOTSTRAP_SEED, band

MODELS = (
    "EleutherAI/pythia-70m",
    "openai-community/gpt2",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-1.5B",
)
JUDGE = "external/deepseek-flash"  # the judge that scored the most VERIFIED poles of each model
UNIT = re.compile(r"/L(\d+)/N(\d+)-(positive|negative)/[^/]+\.json$")


def unit_key(path: str) -> tuple[int, int, str] | None:
    """Return ``(layer, neuron, pole)`` of a neuron record's path, or ``None`` for another unit.

    Args:
        path: The record's path.

    Examples:
        >>> unit_key("wiki/experiments/m/L3/N12-negative/20261101T000000Z.json")
        (3, 12, 'negative')
        >>> unit_key("wiki/experiments/m/L3/H2/20261101T000000Z.json") is None
        True
    """
    match = UNIT.search(path)
    return (int(match[1]), int(match[2]), match[3]) if match else None


def random_units(root: Path, model: str) -> dict[tuple, list[dict]]:
    """Return each randomly drawn neuron pole's records, oldest first.

    A unit is random when its first record says ``selection: random``.

    Args:
        root: The ``wiki/experiments`` folder.
        model: Hugging Face model ID.

    Returns:
        ``{(layer, neuron, pole): [record, ...]}``.
    """
    units: dict[tuple, list[dict]] = {}
    for path in sorted((root / model.replace("/", "--")).glob("L*/N*/*.json")):
        if key := unit_key(path.as_posix()):
            units.setdefault(key, []).append(json.loads(path.read_text()))
    for records in units.values():
        records.sort(key=lambda r: r["verdict"]["timestamp"])
    return {k: v for k, v in units.items() if selection(v[0]) == "random"}


def selection(record: dict) -> str | None:
    """Return how the record's unit was chosen.

    Args:
        record: An experiment record.

    Examples:
        >>> selection({"submission": {"provenance": {"selection": "random"}}})
        'random'
        >>> selection({"submission": {"provenance": None}}) is None
        True
    """
    return (record["submission"].get("provenance") or {}).get("selection")


def hard_negatives(record: dict) -> tuple[int, int]:
    """Return how many of the record's hard negatives passed, and how many it had.

    Args:
        record: An experiment record.

    Examples:
        >>> tests = [{"kind": "hard_negative", "passed": True},
        ...          {"kind": "hard_negative", "passed": False},
        ...          {"kind": "positive_holdout", "passed": True}]
        >>> hard_negatives({"verdict": {"adversarial_test_results": tests}})
        (1, 2)
    """
    tests = [
        t
        for t in record["verdict"].get("adversarial_test_results") or []
        if t["kind"] == "hard_negative"
    ]
    return sum(bool(t["passed"]) for t in tests), len(tests)


def ratio_ci(items: list, num: Callable, den: Callable) -> list[float] | None:
    """Return a 95% bootstrap interval for ``sum(num) / sum(den)``, resampling the items.

    Args:
        items: The units.
        num: Each unit's numerator.
        den: Each unit's denominator.

    Returns:
        ``[low, high]``, or ``None`` when there are no items.

    Examples:
        >>> ratio_ci([(1, 2), (1, 2)], lambda u: u[0], lambda u: u[1])
        [0.5, 0.5]
        >>> ratio_ci([], lambda u: u[0], lambda u: u[1]) is None
        True
    """
    if not items:
        return None
    rng = random.Random(BOOTSTRAP_SEED)
    pairs = [(num(u), den(u)) for u in items]
    shares = []
    for _ in range(BOOTSTRAP):
        pick = rng.choices(pairs, k=len(pairs))
        total = sum(d for _, d in pick)
        shares.append(sum(n for n, _ in pick) / total if total else 0.0)
    shares.sort()
    return [round(shares[int(0.025 * BOOTSTRAP)], 4), round(shares[int(0.975 * BOOTSTRAP) - 1], 4)]


def review_row(firsts: list[dict]) -> dict:
    """Return the review statistics of a group of first experiments.

    Args:
        firsts: Each unit's first experiment record.

    Returns:
        ``units``, ``verified``, ``verified_share`` and its Wilson interval, and the pooled
        hard-negative pass rate with a bootstrap interval over units.
    """
    verified = sum(r["verdict"]["status"] == "VERIFIED" for r in firsts)
    counts = [hard_negatives(r) for r in firsts]
    passed, total = sum(p for p, _ in counts), sum(t for _, t in counts)
    return {
        "units": len(firsts),
        "verified": verified,
        "verified_share": round(verified / len(firsts), 4),
        "verified_ci": wilson(verified, len(firsts)),
        "hard_negatives": total,
        "hard_negative_pass": round(passed / total, 4) if total else None,
        "hard_negative_ci": ratio_ci([c for c in counts if c[1]], lambda c: c[0], lambda c: c[1]),
    }


def review_rows(model: str, units: dict[tuple, list[dict]]) -> Iterable[dict]:
    """Yield the model's review row, then one row for each relative-depth band with poles.

    A model with no random pole gets no row.

    Args:
        model: Hugging Face model ID.
        units: The model's random units, from :func:`random_units`.

    Yields:
        ``review`` rows.
    """
    firsts = {k: v[0] for k, v in units.items()}
    if not firsts:  # no random pole of this model has a review
        return
    yield {"table": "review", "model": model, "band": None, **review_row(list(firsts.values()))}
    for chosen in range(BANDS):
        group = [
            r
            for (layer, _, _), r in firsts.items()
            if band(layer, r["submission"]["model_num_layers"]) == chosen
        ]
        if group:
            yield {"table": "review", "model": model, "band": chosen, **review_row(group)}


def scored(records: list[dict]) -> dict | None:
    """Return the last VERIFIED record of a unit that :data:`JUDGE` scored, or ``None``.

    Args:
        records: The unit's records, oldest first.

    Examples:
        >>> rec = lambda s, j: {"verdict": {"status": s, "explanation_scores":
        ...     {"judge_model": j, "detection": {}}}}
        >>> scored([rec("VERIFIED", JUDGE), rec("REJECTED", JUDGE)]) is not None
        True
        >>> scored([rec("VERIFIED", "external/other")]) is None
        True
    """
    for record in reversed(records):
        scores = record["verdict"].get("explanation_scores") or {}
        good = scores.get("judge_model") == JUDGE and scores.get("detection") is not None
        if record["verdict"]["status"] == "VERIFIED" and good:
            return scores
    return None


def detection_counts(scores: dict) -> dict:
    """Return the judge's counts on the score's held-out windows.

    Args:
        scores: A record's ``explanation_scores``.

    Examples:
        >>> w = [{"label": True, "judged": True}, {"label": False, "judged": True},
        ...      {"label": False, "judged": False}]
        >>> c = detection_counts({"detection_windows": w, "active_windows": 1,
        ...                       "candidate_windows": 4})
        >>> c["tp"], c["fp"], c["pos"], c["neg"], c["active"], c["candidates"]
        (1, 1, 1, 2, 1, 4)
    """
    w = scores["detection_windows"]
    return {
        "tp": sum(x["label"] and x["judged"] for x in w),
        "fp": sum(not x["label"] and x["judged"] for x in w),
        "pos": sum(bool(x["label"]) for x in w),
        "neg": sum(not x["label"] for x in w),
        "active": scores["active_windows"],
        "candidates": scores["candidate_windows"],
    }


def precision_row(model: str, units: dict[tuple, list[dict]]) -> dict | None:
    """Return the model's precision row, or ``None`` when the judge scored none of its poles.

    Args:
        model: Hugging Face model ID.
        units: The model's random units, from :func:`random_units`.

    Returns:
        A ``precision`` row: pooled rates with bootstrap intervals over units.
    """
    counts = [detection_counts(s) for v in units.values() if (s := scored(v))]
    if not counts:
        return None
    row: dict = {"table": "precision", "model": model, "judge": JUDGE, "units": len(counts)}
    for name, num, den in (
        ("precision", "tp", None),
        ("tpr", "tp", "pos"),
        ("fpr", "fp", "neg"),
        ("active_share", "active", "candidates"),
    ):
        n = operator.itemgetter(num)
        d = (lambda c: c["tp"] + c["fp"]) if den is None else operator.itemgetter(den)
        total = sum(d(c) for c in counts)
        row[name] = round(sum(n(c) for c in counts) / total, 4) if total else None
        row[f"{name}_ci"] = ratio_ci(counts, n, d)
    for key in ("tp", "fp", "pos", "neg"):
        row[key] = sum(c[key] for c in counts)
    return row


@click.command()
@click.option("--root", type=click.Path(path_type=Path), default=Path("wiki/experiments"))
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(root: Path, out: Path) -> None:
    """Append the review and precision rows of every model to ``--out``.

    Args:
        root: The ``wiki/experiments`` folder.
        out: Output JSONL path to append rows to.
    """
    with out.open("a") as f:
        for model in MODELS:
            units = random_units(root, model)
            for row in review_rows(model, units):
                f.write(json.dumps(row) + "\n")
            if row := precision_row(model, units):
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
