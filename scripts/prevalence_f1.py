"""Precision and F1 of detection scores at each pole's natural prevalence (issue #14537).

Detection windows are half active by construction, so a detection score is a balanced
score. This script turns each stored score's recall (TPR) and false-positive rate (FPR)
into precision and F1 at a prevalence π, with Eq. 8 of Singh (2026):
precision = TPR·π / (TPR·π + FPR·(1 − π)). Wilson 95% intervals on TPR and FPR bound the
precision and the F1, because both rise with TPR and fall with FPR.

Two prevalences are used. The window prevalence is the main one: the share of the
score's measured held-out 32-token windows that reach the score's threshold. The judge
classifies these windows, so their prevalence matches the rates. The token prevalence is
the scan's ``active_share`` at the review's line. It is the unit of the paper, and is
reported for comparison only.

    uv run python scripts/prevalence_f1.py [--out docs/analyses/prevalence-f1.jsonl]
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from openinterpretability.builder.pages.learned_baseline import wilson
from openinterpretability.core.paths import DEFAULT_WIKI_DIR, experiments_dir
from openinterpretability.core.schemas import AuditRecord, ReviewPolicy, scan_active_share

OUT = Path("docs/analyses/prevalence-f1.jsonl")
BACKFILL = Path("docs/analyses/explanation-scores-backfill.jsonl")
DEPTHS = ("early", "middle", "late")


def precision_at(tpr: float, fpr: float, pi: float) -> float:
    """Eq. 8: the precision of a classifier with these rates at prevalence ``pi``.

    Args:
        tpr: True-positive rate (recall).
        fpr: False-positive rate.
        pi: Prevalence of the positive class.

    Returns:
        The precision. It is 0 when the classifier calls nothing positive.

    Examples:
        >>> round(precision_at(0.6, 0.1, 0.01), 3)
        0.057
        >>> precision_at(0.0, 0.0, 0.5)
        0.0
    """
    called = tpr * pi + fpr * (1 - pi)
    return tpr * pi / called if called else 0.0


def f1_at(tpr: float, fpr: float, pi: float) -> float:
    """The F1 at prevalence ``pi``: the harmonic mean of Eq. 8's precision and the TPR.

    Args:
        tpr: True-positive rate (recall).
        fpr: False-positive rate.
        pi: Prevalence of the positive class.

    Returns:
        The F1. It is 0 when precision and recall are both 0.

    Examples:
        >>> f1_at(1.0, 1.0, 0.25)  # "always active": 2π / (1 + π)
        0.4
        >>> f1_at(0.0, 0.2, 0.5)
        0.0
    """
    p = precision_at(tpr, fpr, pi)
    return 2 * p * tpr / (p + tpr) if p + tpr else 0.0


def f1_interval(tp: int, n_pos: int, fp: int, n_neg: int, pi: float) -> tuple[float, float]:
    """The F1 at the ends of the Wilson intervals on the TPR and the FPR.

    Args:
        tp: Active windows that the judge called active.
        n_pos: Active windows judged.
        fp: Inactive windows that the judge called active.
        n_neg: Inactive windows judged.
        pi: Prevalence of the positive class.

    Returns:
        (lower, upper): the F1 at (low TPR, high FPR) and at (high TPR, low FPR).

    Examples:
        >>> lo, hi = f1_interval(5, 10, 1, 10, 0.1)
        >>> lo < f1_at(0.5, 0.1, 0.1) < hi
        True
    """
    tpr_lo, tpr_hi = wilson(tp, n_pos)
    fpr_lo, fpr_hi = wilson(fp, n_neg)
    return f1_at(tpr_lo, fpr_hi, pi), f1_at(tpr_hi, fpr_lo, pi)


def row(record: AuditRecord, scores, policy: ReviewPolicy) -> dict | None:
    """One analysis row for a record's detection score, or ``None`` if it has no F1.

    A score has no F1 when its judge answered no active or no inactive window, or when
    no held-out window was active (π = 0).

    Args:
        record: The audit record.
        scores: The record's explanation scores (its own or backfilled).
        policy: The policy whose line defines the scan's token prevalence.
    """
    judged = [w for w in scores.detection_windows if w.judged is not None]
    pos = [w.judged for w in judged if w.label]
    neg = [w.judged for w in judged if not w.label]
    if not pos or not neg or not scores.candidate_windows or not scores.active_windows:
        return None
    tp, fp = sum(pos), sum(neg)
    det = scores.detection
    weighted = det is not None and det.weighted_specificity is not None
    # An importance draw over-samples look-alike inactive windows (#3595): its weights
    # estimate the FPR of a uniform draw.
    fpr = 1 - det.weighted_specificity if weighted else fp / len(neg)
    fp_count = round(fpr * len(neg))
    tpr = tp / len(pos)
    pi = scores.active_windows / scores.candidate_windows
    lo, hi = f1_interval(tp, len(pos), fp_count, len(neg), pi)
    token_pi = scan_active_share(record.submission, policy)
    ident, verdict = record.submission.identifier, record.verdict
    return {
        "slug": ident.slug, "time": verdict.timestamp.isoformat(), "status": verdict.status,
        "model": ident.model_name, "layer": ident.layer, "judge": scores.judge_model,
        "n_pos": len(pos), "n_neg": len(neg), "tp": tp, "fp": fp,
        "tpr": tpr, "fpr": fpr, "fpr_weighted": weighted,
        "balanced_accuracy": (tpr + 1 - fpr) / 2,
        "pi_window": pi, "precision": precision_at(tpr, fpr, pi),
        "f1": f1_at(tpr, fpr, pi), "f1_lo": lo, "f1_hi": hi,
        "f1_always": f1_at(1.0, 1.0, pi),
        "pi_token": token_pi,
        "f1_token": f1_at(tpr, fpr, token_pi) if token_pi else None,
    }  # fmt: skip


def load(wiki_dir: Path = DEFAULT_WIKI_DIR, backfill: Path = BACKFILL) -> tuple[list[dict], int]:
    """Rows for every neuron-pole record with a detection score, and the count skipped.

    A record with no detection score of its own takes its backfilled score, if any
    (``scripts/score_backfill.py``).

    Args:
        wiki_dir: Root directory holding the wiki experiment records.
        backfill: Path to the JSONL file of backfilled explanation scores.
    """
    from verified_vs_detection import backfilled

    extra, policy = backfilled(backfill), ReviewPolicy()
    paths = sorted(experiments_dir(wiki_dir).rglob("*.json"))
    out, skipped = [], 0
    for i, path in enumerate(paths):
        if i % 1000 == 0:
            print(f"{i}/{len(paths)} records read", flush=True)
        record = AuditRecord.model_validate_json(path.read_text())
        verdict, ident = record.verdict, record.submission.identifier
        scores = verdict.explanation_scores if verdict else None
        # Records scored before scoring was routine carry their scores in the backfill.
        if scores is None or scores.detection is None:
            scores = extra.get(str(path), scores)
        if ident.kind != "mlp_neuron_pole" or scores is None or scores.detection is None:
            continue
        r = row(record, scores, policy)
        if r is None:
            skipped += 1
        else:
            out.append(r)
    return out, skipped


def depth(rows: list[dict]) -> dict[str, str]:
    """Each model's layers in thirds, by the deepest layer that the rows hold.

    Args:
        rows: Analysis rows with ``model`` and ``layer``.

    Returns:
        A map from ``"<model>/<layer>"`` to ``early``, ``middle`` or ``late``.

    Examples:
        >>> depth([{"model": "m", "layer": 0}, {"model": "m", "layer": 5}])
        {'m/0': 'early', 'm/5': 'late'}
    """
    deepest: dict[str, int] = defaultdict(int)
    for r in rows:
        deepest[r["model"]] = max(deepest[r["model"]], r["layer"])
    return {
        f"{r['model']}/{r['layer']}": DEPTHS[min(2, 3 * r["layer"] // (deepest[r["model"]] + 1))]
        for r in rows
    }


def quartiles(xs: list[float]) -> list[float] | None:
    """The 25th, 50th and 75th percentiles, or ``None`` for fewer than two values.

    Args:
        xs: Values to summarise.

    Examples:
        >>> quartiles([1.0, 2.0, 3.0, 4.0, 5.0])
        [2.0, 3.0, 4.0]
    """
    if len(xs) < 2:
        return None
    q = statistics.quantiles(xs, n=4, method="inclusive")
    return [round(v, 4) for v in q]


def summary(rows: list[dict]) -> dict:
    """The distribution of prevalence, precision and F1 over ``rows``.

    Args:
        rows: Analysis rows.

    Examples:
        >>> r = {"pi_window": 0.5, "precision": 0.5, "f1": 0.6, "f1_lo": 0.5, "f1_hi": 0.7,
        ...      "f1_always": 0.67, "balanced_accuracy": 0.6, "f1_token": None}
        >>> s = summary([r, dict(r, f1=0.8, f1_lo=0.7)])
        >>> s["n"], s["beats_always"], s["beats_always_ci"]
        (2, 0.5, 0.5)
    """
    n = len(rows)
    tok = [r["f1_token"] for r in rows if r["f1_token"] is not None]
    return {
        "n": n,
        "balanced_accuracy": quartiles([r["balanced_accuracy"] for r in rows]),
        "pi_window": quartiles([r["pi_window"] for r in rows]),
        "precision": quartiles([r["precision"] for r in rows]),
        "f1": quartiles([r["f1"] for r in rows]),
        "f1_always": quartiles([r["f1_always"] for r in rows]),
        "beats_always": round(sum(r["f1"] > r["f1_always"] for r in rows) / n, 4) if n else None,
        "beats_always_ci": round(sum(r["f1_lo"] > r["f1_always"] for r in rows) / n, 4)
        if n
        else None,
        "f1_token": quartiles(tok),
    }


def strata(rows: list[dict], key) -> dict[str, dict]:
    """``summary`` for each value of ``key(row)``.

    Args:
        rows: Analysis rows.
        key: Callable giving each row's group.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    return {k: summary(v) for k, v in sorted(groups.items())}


def analyse(rows: list[dict], skipped: int) -> dict:
    """The analysis: overall, newest per unit, and by verdict, model and depth.

    Args:
        rows: Analysis rows.
        skipped: Scores left out because they have no F1.
    """
    newest: dict[str, dict] = {}
    for r in rows:
        if r["slug"] not in newest or r["time"] > newest[r["slug"]]["time"]:
            newest[r["slug"]] = r
    thirds = depth(rows)
    return {
        "skipped": skipped,
        "all": summary(rows),
        "newest_per_unit": summary(list(newest.values())),
        "by_status": strata(rows, lambda r: r["status"]),
        "by_model": strata(rows, lambda r: r["model"]),
        "by_depth": strata(rows, lambda r: thirds[f"{r['model']}/{r['layer']}"]),
        "verified_by_model": strata(
            [r for r in rows if r["status"] == "VERIFIED"], lambda r: r["model"]
        ),
    }


def dump(result: dict) -> str:
    """JSON with one line for each summary, so the file stays short.

    Args:
        result: The output of :func:`analyse`.

    Examples:
        >>> print(dump({"skipped": 1, "by": {"a": {"n": 2}}}), end="")
        {
         "skipped": 1,
         "by": {
          "a": {"n": 2}
         }
        }
    """
    lines = []
    for key, value in result.items():
        if isinstance(value, dict) and all(isinstance(v, dict) for v in value.values()):
            inner = [f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in value.items()]
            lines.append(f" {json.dumps(key)}: {{\n" + ",\n".join(inner) + "\n }")
        else:
            lines.append(f" {json.dumps(key)}: {json.dumps(value)}")
    return "{\n" + ",\n".join(lines) + "\n}\n"


def main() -> None:
    """Write the rows and print the summary as JSON."""
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    rows, skipped = load()
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    text = dump(analyse(rows, skipped))
    args.out.with_suffix(".json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
