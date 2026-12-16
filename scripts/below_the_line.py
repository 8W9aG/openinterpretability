"""Whether VERIFIED explanations hold for weak activations, below the 0.25 × max line (#5135).

In the toy models of Elhage et al. (2022), a neuron's largest activations follow one
feature, and its weaker activations are more polysemantic
(``docs/literature/toy-models-of-superposition.md``). The review counts a window as active
at 0.25 × the scan maximum. So a VERIFIED explanation can describe only the strong feature.
This script asks how often the judge flags a window that peaks under the line but well
above zero, against windows that peak near zero.

Each review runs ``open-interpretability score`` and keeps each detection window in the
record, with its activations and the judge's yes or no. The inactive windows are drawn at
random from the held-out text, so many of them peak between 0.05 and 0.25 × max. Each
judged window goes in a band by its peak, as a share of the pole's maximum:

* **null**: the peak is below ``WEAK`` (0.05) × max.
* **weak**: the peak is from ``WEAK`` × max to the line.
* **active**: the record labels the window active (its peak is at or above the line).

Position 0 is left out of the peak. Each window runs through the model alone, so
position 0 is the start of the sequence. The script writes one row for each pole, then the
summary rows::

    uv run python scripts/below_the_line.py --out docs/analyses/below-the-line.jsonl
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from score_bands import mean, standing_verified  # noqa: E402  (a script beside this one)
from score_by_range import interval, judge_family  # noqa: E402

WEAK = 0.05  # the lower edge of the weak band, as a share of the pole's maximum
BANDS = ("null", "weak", "active")
# The edges of the fine bins, as a share of the pole's maximum. The last bin is open.
EDGES = (0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 0.75)
PERMUTATIONS = 1000


def band(peak: float, top: float, active: bool) -> str:
    """Return the band of one window.

    Args:
        peak: The window's peak over its measured tokens.
        top: The pole's maximum activation in its scan.
        active: Whether the record labels the window active.

    Returns:
        ``"active"``, ``"weak"`` or ``"null"``.
    """
    if active:
        return "active"
    return "weak" if peak >= WEAK * top else "null"


def fine_bin(fraction: float) -> int:
    """Return the index of the fine bin that holds ``fraction``.

    Args:
        fraction: A window's peak as a share of the pole's maximum.

    Returns:
        The index ``i`` with ``EDGES[i] <= fraction < EDGES[i + 1]``. A fraction below 0
        goes in bin 0, and one at or above the last edge goes in the last bin.
    """
    i = 0
    while i + 1 < len(EDGES) and fraction >= EDGES[i + 1]:
        i += 1
    return i


def pole_row(record) -> dict | None:
    """Return the windows of one VERIFIED record, or ``None`` when it keeps none.

    Args:
        record: An ``AuditRecord``.

    Returns:
        The pole's slug, model, layer, judge and line, and one entry for each judged
        detection window: its band, its peak as a share of the maximum, the judge's answer
        and the embedding similarity of the window to the explanation.
    """
    scores = record.verdict.explanation_scores
    top = abs(record.submission.max_activation or 0.0)
    if scores is None or not scores.detection_windows or top <= 0:
        return None
    windows = []
    for w in scores.detection_windows:
        if w.judged is None:
            continue
        peak = max(w.activations[1:], default=0.0)
        windows.append({
            "band": band(peak, top, bool(w.label)), "fraction": round(peak / top, 4),
            "judged": bool(w.judged), "similarity": w.similarity,
        })  # fmt: skip
    if not windows:
        return None
    ident = record.submission.identifier
    return {
        "table": "pole", "slug": ident.slug, "model": ident.model_name, "layer": ident.layer,
        "judge": judge_family(scores.judge_model), "line": round(scores.threshold / top, 4),
        "windows": windows,
    }  # fmt: skip


def flag_rate(windows: list[dict]) -> float | None:
    """Return the share of ``windows`` that the judge flags, or ``None`` when it is empty.

    Args:
        windows: Window entries of :func:`pole_row`.
    """
    return sum(w["judged"] for w in windows) / len(windows) if windows else None


def lift(weak: float, null: float, active: float) -> float | None:
    """Return how much of the explanation's lift above the null holds below the line.

    Args:
        weak: The flag rate in the weak band.
        null: The flag rate in the null band.
        active: The flag rate on active windows.

    Returns:
        ``(weak - null) / (active - null)``: 0 when weak windows are flagged as often as
        null ones, 1 when as often as active ones. ``None`` when ``active <= null``.
    """
    return (weak - null) / (active - null) if active > null else None


def paired(rows: list[dict], seed: int = 0, permutations: int = PERMUTATIONS) -> dict:
    """Return the mean weak − null flag rate over poles, against a permutation null.

    Each pole is its own control, so a judge that flags all of one pole's windows more
    often does not count. The null shuffles the band labels of each pole's weak and null
    windows, and keeps the judge's answers. So it is the difference that a judge whose
    answers do not depend on the peak would give. Some poles also have active windows.
    Over them, it also gives the active − null difference and the within-pole lift. The
    lift is the first mean over the second.

    Args:
        rows: The pole rows.
        seed: The random seed of the permutations.
        permutations: The number of permutations.

    Returns:
        ``poles`` (the poles with both bands), ``difference`` with a 95% bootstrap interval
        over poles, the null's mean and 97.5th percentile, and ``p``, the share of
        permutations whose difference is at least the observed one (with the observed
        one counted). Then ``poles_all_bands``, and over those poles ``weak_minus_null`` and
        ``active_minus_null``, each with an interval, and ``lift``.
    """
    pairs, triples = [], []
    for row in rows:
        by_band = {b: [w["judged"] for w in row["windows"] if w["band"] == b] for b in BANDS}
        if by_band["weak"] and by_band["null"]:
            pairs.append((by_band["weak"], by_band["null"]))
            if by_band["active"]:
                triples.append([sum(v) / len(v) for v in (by_band[b] for b in BANDS)])
    if not pairs:
        return {"poles": 0, "difference": None}
    diffs = [sum(w) / len(w) - sum(n) / len(n) for w, n in pairs]
    observed = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    null_means = []
    for _ in range(permutations):
        total = 0.0
        for weak, null in pairs:
            pooled = weak + null
            rng.shuffle(pooled)
            total += sum(pooled[: len(weak)]) / len(weak) - sum(pooled[len(weak) :]) / len(null)
        null_means.append(total / len(pairs))
    null_means.sort()
    beyond = sum(m >= observed for m in null_means)
    out = {
        "poles": len(pairs), "difference": round(observed, 4),
        "interval": [round(x, 4) for x in interval(diffs)],
        "null_mean": round(sum(null_means) / permutations, 4),
        "null_975": round(null_means[int(0.975 * permutations) - 1], 4),
        "p": round((beyond + 1) / (permutations + 1), 4), "poles_all_bands": len(triples),
    }  # fmt: skip
    if triples:
        weak_gap = [w - n for n, w, _ in triples]
        active_gap = [a - n for n, _, a in triples]
        out["weak_minus_null"] = round(sum(weak_gap) / len(weak_gap), 4)
        out["weak_interval"] = [round(x, 4) for x in interval(weak_gap)]
        out["active_minus_null"] = round(sum(active_gap) / len(active_gap), 4)
        out["active_interval"] = [round(x, 4) for x in interval(active_gap)]
        value = lift(out["weak_minus_null"], 0.0, out["active_minus_null"])
        out["lift"] = None if value is None else round(value, 3)
    return out


def group_row(rows: list[dict], by: str, group: str) -> dict:
    """Return the band summary of one group of poles.

    Args:
        rows: The pole rows of the group.
        by: What the group is cut by: ``"all"``, ``"model"`` or ``"judge"``.
        group: The group's name.

    Returns:
        For each band, the windows, the pooled flag rate and the mean flag rate over poles
        with a 95% bootstrap interval. Also the mean over poles of each pole's AUROC, for weak
        and for active windows against null ones, of the judge's answer and of the
        embedding similarity of the window to the explanation. Last, the paired
        weak − null difference (:func:`paired`).
    """
    out: dict = {"table": "bands", "by": by, "group": group, "poles": len(rows)}
    pooled: dict[str, list[dict]] = {b: [] for b in BANDS}
    for row in rows:
        for w in row["windows"]:
            pooled[w["band"]].append(w)
    for b in BANDS:
        per_pole = [flag_rate([w for w in r["windows"] if w["band"] == b]) for r in rows]
        per_pole = [p for p in per_pole if p is not None]
        out[b] = {
            "windows": len(pooled[b]), "poles": len(per_pole), "pooled": mean(
                [float(w["judged"]) for w in pooled[b]]),
            "mean": mean(per_pole),
            "interval": [round(x, 3) for x in interval(per_pole)] if per_pole else None,
        }  # fmt: skip
    for kind, key in (("judge", "judged"), ("embedding", "similarity")):
        for upper in ("weak", "active"):
            per_pole = []
            for row in rows:
                pos = [float(w[key]) for w in row["windows"]
                       if w["band"] == upper and w[key] is not None]  # fmt: skip
                neg = [float(w[key]) for w in row["windows"]
                       if w["band"] == "null" and w[key] is not None]  # fmt: skip
                value = auroc(pos, neg)
                if value is not None:
                    per_pole.append(value)
            out[f"auroc_{kind}_{upper}"] = {
                "poles": len(per_pole), "mean": mean(per_pole),
                "interval": [round(x, 3) for x in interval(per_pole)] if per_pole else None,
            }  # fmt: skip
    out["paired"] = paired(rows)
    return out


def auroc(positive: list[float], negative: list[float]) -> float | None:
    """Return the chance that a random positive scores above a random negative.

    Ties count one half. It is computed from ranks, so it is fast for many windows. It is
    ``None`` when either list is empty.

    Args:
        positive: The scores of the positive windows.
        negative: The scores of the negative windows.
    """
    if not positive or not negative:
        return None
    ranked = sorted([(v, 1) for v in positive] + [(v, 0) for v in negative])
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        mid = (i + j + 1) / 2  # the mean rank of a run of ties, ranks from 1
        rank_sum += mid * sum(lab for _, lab in ranked[i:j])
        i = j
    n_pos, n_neg = len(positive), len(negative)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def curve_rows(rows: list[dict]) -> list[dict]:
    """Return the flag rate in each fine bin of peak fraction, over all poles.

    Poles differ in how often the judge flags any window. So each bin also gives the
    within-pole rate. That is the bin's flag rate minus the pole's own null rate. It is
    averaged over the poles with windows in both.

    Args:
        rows: The pole rows.

    Returns:
        One row for each fine bin with a window: its edges, the windows, the poles, the
        pooled flag rate, the mean over poles with a 95% bootstrap interval, and
        ``over_null``, the mean within-pole rate with its interval.
    """
    out = []
    for i, low in enumerate(EDGES):
        high = EDGES[i + 1] if i + 1 < len(EDGES) else None
        per_pole, over_null, windows, flagged = [], [], 0, 0
        for row in rows:
            members = [w for w in row["windows"] if fine_bin(w["fraction"]) == i]
            if not members:
                continue
            rate = flag_rate(members)
            per_pole.append(rate)
            windows += len(members)
            flagged += sum(w["judged"] for w in members)
            null = flag_rate([w for w in row["windows"] if w["band"] == "null"])
            if null is not None:
                over_null.append(rate - null)
        if not per_pole:
            continue
        out.append({
            "table": "curve", "low": low, "high": high, "windows": windows,
            "poles": len(per_pole), "pooled": round(flagged / windows, 3),
            "mean": mean(per_pole), "interval": [round(x, 3) for x in interval(per_pole)],
            "over_null": mean(over_null),
            "over_null_interval": [round(x, 3) for x in interval(over_null)]
            if over_null else None,
        })  # fmt: skip
    return out


def compact(row: dict) -> dict:
    """Return a pole row with counts in place of its windows, for the JSONL file.

    Args:
        row: A pole row of :func:`pole_row`.

    Returns:
        The row without ``windows``. For each band, ``[windows, flagged]``, and for each
        fine bin with a window, ``[bin index, windows, flagged]``.
    """
    out = {k: v for k, v in row.items() if k != "windows"}
    for b in BANDS:
        members = [w for w in row["windows"] if w["band"] == b]
        out[b] = [len(members), sum(w["judged"] for w in members)]
    binned = [(fine_bin(w["fraction"]), w["judged"]) for w in row["windows"]]
    bins = [i for i, _ in binned]
    out["bins"] = [
        [i, bins.count(i), sum(judged for j, judged in binned if j == i)] for i in sorted(set(bins))
    ]
    return out


def summary_rows(rows: list[dict], others: int = 0) -> list[dict]:
    """Return the count row, the curve rows and the band rows: pooled, by model, by judge.

    Args:
        rows: The pole rows.
        others: The count of VERIFIED units that are not neuron poles.
    """
    out: list[dict] = [{
        "table": "count", "poles": len(rows), "windows": sum(len(r["windows"]) for r in rows),
        "other_units_left_out": others, "weak": WEAK,
    }]  # fmt: skip
    out.extend(curve_rows(rows))
    groups: list[tuple[str, str, list[dict]]] = [("all", "all", rows)]
    for by in ("model", "judge"):
        for name in sorted({r[by] for r in rows}):
            groups.append((by, name, [r for r in rows if r[by] == name]))
    out.extend(group_row(members, by, name) for by, name, members in groups)
    return out


@click.command()
@click.option("--wiki-dir", type=click.Path(file_okay=False, path_type=Path), default=Path("wiki"))
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(wiki_dir: Path, out: Path) -> None:
    """Write the summary rows and the pole rows.

    Args:
        wiki_dir: The registry's wiki directory.
        out: The JSONL file to write.
    """
    records, others = standing_verified(wiki_dir)
    rows = [row for row in map(pole_row, records) if row]
    if not rows:
        sys.exit("no VERIFIED record keeps judged detection windows")
    rows.sort(key=lambda r: r["slug"])
    summary = summary_rows(rows, others)
    out.write_text("".join(json.dumps(r) + "\n" for r in [*summary, *map(compact, rows)]))
    for row in summary:
        if row["table"] != "bands" or row["by"] in ("all", "model"):
            click.echo(json.dumps(row))
    click.echo(f"wrote {len(summary)} summary rows and {len(rows)} pole rows → {out}")


if __name__ == "__main__":
    main()
