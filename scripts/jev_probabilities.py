"""Whether Jev's probabilities rank the windows that its fixed cut calls all "yes" (#14262).

``score-chance.md`` (#3600) looked at Jev's stored scores. On 20% of its detection scores
and 33% of its fuzzing scores, Jev answers "yes" to every window. Each such score has a balanced
accuracy of 0.50. Jev gives a probability for each window, and the cut (0.35 for detection
and 0.20 for fuzzing) drops the order of the windows.

This script samples stored Jev scores from ``score-chance.jsonl.gz``. It takes scores with
a uniform "yes" answer, and as a control, scores with both answers. For each one, it asks
Jev again on the stored explanation and windows, and computes the AUROC of the
probabilities against the stored labels. Write-up: ``docs/analyses/jev-probabilities.md``.

    uv run python scripts/jev_probabilities.py
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from score_sanity import dump  # noqa: E402  (a script beside this one)

JUDGE = "typesafe/jev-latest"
KINDS = ("detection", "fuzzing")
GROUPS = ("yes", "both")  # a uniform "yes" answer, and the control: both answers
PER_GROUP = 40  # scores asked again for each kind and group
SEED = 14262
WORKERS = 8


def sample(rows: Sequence[dict], per_group: int, seed: int) -> list[dict]:
    """Draw ``per_group`` Jev scores for each kind and group, in a fixed order.

    Args:
        rows: Rows of ``score-chance.jsonl.gz``.
        per_group: Number of scores to draw for each kind and group.
        seed: Seed of the draw.

    Returns:
        The drawn rows, by kind, then by group.

    >>> rows = [{"judge": JUDGE, "kind": k, "answer": a, "record": f"{k}{a}{i}"}
    ...         for k in KINDS for a in ("yes", "both", "no") for i in range(3)]
    >>> [r["record"] for r in sample(rows, 1, 0)]
    ['detectionyes1', 'detectionboth1', 'fuzzingyes0', 'fuzzingboth1']
    """
    rng = random.Random(seed)
    out = []
    for kind in KINDS:
        for group in GROUPS:
            pool = [r for r in rows if r["judge"] == JUDGE and r["kind"] == kind]
            pool = [r for r in pool if r["answer"] == group]
            out += rng.sample(pool, min(per_group, len(pool)))
    return out


def ask_again(row: dict, root: Path) -> dict:
    """Ask Jev again on one stored score, and compare the probabilities with the labels.

    Args:
        row: One row of ``score-chance.jsonl.gz``.
        root: The folder that holds ``row["record"]``.

    Returns:
        The row's record, kind and group, with the new balanced accuracy at the cut, the
        AUROC of the probabilities and the share of new "yes" answers.
    """
    from openinterpretability.agents.jev import cut, window_probabilities
    from openinterpretability.agents.judge import TaskWindow
    from openinterpretability.core.schemas import AuditRecord
    from openinterpretability.harness.scoring.explanation_scores import auroc

    record = AuditRecord.model_validate_json((root / row["record"]).read_text())
    scores = record.verdict.explanation_scores
    kind = row["kind"]
    stored = [w for w in getattr(scores, f"{kind}_windows") if w.judged is not None]
    windows = [TaskWindow(text=w.text, tokens=w.tokens, highlighted=w.highlighted) for w in stored]
    probs = window_probabilities(JUDGE, scores.explanation, windows, kind=kind)
    chosen = set(cut(probs, kind))
    answers = [i in chosen for i in range(1, len(windows) + 1)]
    labels = [w.label for w in stored]
    pos = [a for a, y in zip(answers, labels, strict=True) if y]
    neg = [a for a, y in zip(answers, labels, strict=True) if not y]
    return {
        "record": row["record"],
        "kind": kind,
        "group": row["answer"],
        "windows": len(windows),
        "yes_share": round(sum(answers) / len(answers), 4),
        # score-chance.jsonl.gz keeps only scores with both labels, so neither list is empty.
        "balanced_accuracy": round((sum(pos) / len(pos) + 1 - sum(neg) / len(neg)) / 2, 4),
        "auroc": round(auroc(probs, labels), 4),
        "probabilities": [round(p, 4) for p in probs],
        "labels": labels,
    }


def summary(rows: Sequence[dict]) -> dict:
    """The share of scores whose AUROC is above 0.5, where the balanced accuracy is 0.50.

    Args:
        rows: Rows from ``ask_again`` for one kind and group.

    Returns:
        Counts, the mean AUROC and balanced accuracy, and the shares of interest.

    >>> s = summary([{"auroc": 0.7, "balanced_accuracy": 0.5, "yes_share": 1.0},
    ...              {"auroc": 0.4, "balanced_accuracy": 0.6, "yes_share": 0.5}])
    >>> s["at_half"], s["at_half_auroc_above_half"], s["auroc_above_half"]
    (1, 1, 0.5)
    >>> summary([])
    {'scores': 0}
    """
    n = len(rows)
    if not n:  # a group with no stored score to draw from
        return {"scores": 0}
    half = [r for r in rows if r["balanced_accuracy"] == 0.5]
    return {
        "scores": n,
        "mean_auroc": round(sum(r["auroc"] for r in rows) / n, 4),
        "mean_balanced_accuracy": round(sum(r["balanced_accuracy"] for r in rows) / n, 4),
        "auroc_above_half": round(sum(r["auroc"] > 0.5 for r in rows) / n, 4),
        "auroc_at_least_0.7": round(sum(r["auroc"] >= 0.7 for r in rows) / n, 4),
        "uniform_yes_again": round(sum(r["yes_share"] == 1.0 for r in rows) / n, 4),
        "at_half": len(half),
        "at_half_auroc_above_half": sum(r["auroc"] > 0.5 for r in half),
    }


def main() -> None:
    """Ask Jev again on the sample, and write the rows and the tables."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--rows", type=Path, default=Path("docs/analyses/score-chance.jsonl.gz"))
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--per-group", type=int, default=PER_GROUP)
    ap.add_argument("--out", type=Path, default=Path("docs/analyses/jev-probabilities.json"))
    ap.add_argument(
        "--out-rows", type=Path, default=Path("docs/analyses/jev-probabilities.jsonl.gz")
    )
    args = ap.parse_args()
    rows = [json.loads(line) for line in gzip.decompress(args.rows.read_bytes()).splitlines()]
    # Ask in parallel: each score is one Jev call, and the calls are independent.
    drawn = sample(rows, args.per_group, SEED)
    with ThreadPoolExecutor(WORKERS) as pool:
        asked = list(pool.map(lambda r: ask_again(r, args.root), drawn))
    text = "".join(json.dumps(r) + "\n" for r in asked).encode()
    args.out_rows.write_bytes(gzip.compress(text, mtime=0))
    result = {
        kind: {
            g: summary([r for r in asked if (r["kind"], r["group"]) == (kind, g)]) for g in GROUPS
        }
        for kind in KINDS
    }
    args.out.write_text(dump({"judge": JUDGE, "seed": SEED, **result}) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
