"""Whether VERIFIED explanations hold across a pole's activation range (#3222).

A concept often sits in one band of a unit's activations. "Neurons Speak in Ranges"
(``docs/literature/neurons-speak-in-ranges.md``) finds this. The review counts a
window as active at 0.25 × the scan maximum. So an explanation could pass on its top band
alone. This script asks how often the explanation of a VERIFIED pole fails a lower band.

Each review runs ``open-interpretability score`` and keeps the result in the record. The
active held-out windows are cut into equal-count bins (bands) by their peak. Each band
gives the same number of windows, and as many inactive windows are added. The record keeps
the judge's recall in each band (``r_q``) and its false positive rate on the inactive
windows (``FPR``). From these, for each band:

* **Band precision** ``p_q = r_q / (r_q + FPR)``. It is the precision of the explanation
  on a balanced set of band-q windows and inactive windows. It is ``None`` when
  ``r_q + FPR = 0``.
* **Band failure** ``r_q <= FPR``. The judge flags the band's windows no more often than
  inactive text, so the explanation does not tell the band apart (``p_q <= 0.5``).

It reads the standing VERIFIED record of each neuron pole in ``wiki/``, for every model.
It writes one row for each pole, then summary rows by model, by depth and by layer::

    uv run python scripts/score_bands.py --out docs/analyses/score-bands.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from score_by_range import BINS, interval  # noqa: E402  (a script beside this one)

KINDS = ("detection", "fuzzing")
DEPTHS = ("early", "middle", "late")  # the thirds of relative depth


def standing_verified(wiki_dir: Path) -> tuple[list, int]:
    """Return the standing VERIFIED record of each neuron pole, and the count of other units.

    Args:
        wiki_dir: The registry's wiki directory.

    Returns:
        The records of the neuron poles, and the count of VERIFIED units of other kinds
        (attention heads, features), which this analysis leaves out.
    """
    from openinterpretability.builder.archive.wiki import load_archive
    from openinterpretability.builder.registry.tree import build_tree
    from openinterpretability.core.errata import load_errata

    records, others = [], 0
    for node in build_tree(load_archive(wiki_dir), load_errata(wiki_dir)):
        for layer in node.layers:
            for unit in layer.units:
                for standing in unit.standings.values():
                    if not standing.verified:
                        continue
                    if unit.is_neuron:
                        records.append(standing.lead.record)
                    else:
                        others += 1
    return records, others


def depth(layer: int, layers: int | None) -> str | None:
    """Return the third of the model that ``layer`` sits in.

    Args:
        layer: The layer, from 0.
        layers: The model's number of layers, or ``None`` when the record lacks it.

    Returns:
        ``"early"``, ``"middle"`` or ``"late"`` by ``layer / (layers - 1)``, or ``None``.
    """
    if not layers or layers < 2:
        return None
    return DEPTHS[min(int(3 * layer / (layers - 1)), 2)]


def band_scores(score: dict | None) -> dict | None:
    """Return the recall, precision and failure of each band for one judge score.

    Args:
        score: A ``JudgeScore`` as a dict, or ``None``.

    Returns:
        ``recall``, ``precision`` and ``fails``, one value for each band, or ``None`` when
        the score has no false positive rate or not ``BINS`` bands. A band with no labelled
        window has ``None`` in each list.
    """
    if not score or score.get("false_positive_rate") is None:
        return None
    recall = score.get("recall_by_quantile") or []
    if len(recall) != BINS:
        return None
    fpr = score["false_positive_rate"]
    precision = [None if r is None or r + fpr == 0 else round(r / (r + fpr), 4) for r in recall]
    fails = [None if r is None else r <= fpr for r in recall]
    return {"fpr": fpr, "recall": recall, "precision": precision, "fails": fails}


def pole_row(record) -> dict | None:
    """Return the row of one VERIFIED record, or ``None`` when its scores have no bands.

    Args:
        record: An ``AuditRecord``.

    Returns:
        The pole's slug, model, layer, depth, judge, and band scores for each kind.
    """
    scores = record.verdict.explanation_scores
    if scores is None or scores.quantiles != BINS:
        return None
    by_kind = {kind: band_scores(getattr(scores, kind) and getattr(scores, kind).model_dump())
               for kind in KINDS}  # fmt: skip
    if by_kind["detection"] is None:
        return None
    ident = record.submission.identifier
    return {
        "table": "pole", "slug": ident.slug, "model": ident.model_name, "layer": ident.layer,
        "depth": depth(ident.layer, record.submission.model_num_layers),
        "judge": scores.judge_model, **by_kind,
    }  # fmt: skip


def share(values: list[bool]) -> dict:
    """Return the share of ``True`` in ``values``, with a 95% bootstrap interval.

    Args:
        values: One outcome for each pole.

    Returns:
        ``n``, ``share`` and ``interval``. ``share`` and ``interval`` are ``None`` when
        ``values`` is empty.
    """
    if not values:
        return {"n": 0, "share": None, "interval": None}
    floats = [float(v) for v in values]
    return {"n": len(values), "share": round(sum(floats) / len(floats), 3),
            "interval": [round(x, 3) for x in interval(floats)]}  # fmt: skip


def mean(values: list[float]) -> float | None:
    """Return the mean of ``values`` to 3 places, or ``None`` when it is empty.

    Args:
        values: The values to average.

    Returns:
        The mean, rounded to 3 places, or ``None``.
    """
    return round(sum(values) / len(values), 3) if values else None


def group_row(rows: list[dict], kind: str, by: str, group: str) -> dict:
    """Return the band summary of ``rows`` for one kind of score.

    Args:
        rows: The pole rows of the group.
        kind: ``"detection"`` or ``"fuzzing"``.
        by: What the group is cut by: ``"all"``, ``"model"``, ``"depth"`` or ``"layer"``.
        group: The group's name.

    Returns:
        For each band, the mean recall and precision over the poles, and the share of
        poles that fail it. ``low_not_top`` is the share of poles that fail the bottom band
        but not the top band, of those with both bands, and ``top_not_low`` the reverse.
        With 5 windows a band, chance alone makes some poles fail a band, and it does so
        in both directions. So ``excess``, the first share minus the second with a 95%
        bootstrap interval, is the share of poles that fail the bottom band beyond chance.
    """
    scored = [r[kind] for r in rows if r[kind]]
    per_band = []
    for b in range(BINS):
        per_band.append({
            "recall": mean([s["recall"][b] for s in scored if s["recall"][b] is not None]),
            "precision": mean([s["precision"][b] for s in scored
                               if s["precision"][b] is not None]),
            "fails": share([s["fails"][b] for s in scored if s["fails"][b] is not None]),
        })  # fmt: skip
    both = [s["fails"] for s in scored if None not in (s["fails"][0], s["fails"][-1])]
    gaps = [float(f[0]) - float(f[-1]) for f in both]
    return {
        "table": "bands", "kind": kind, "by": by, "group": group, "poles": len(scored),
        "fpr": mean([s["fpr"] for s in scored]), "bands": per_band,
        "low_not_top": share([f[0] and not f[-1] for f in both]),
        "top_not_low": share([f[-1] and not f[0] for f in both]),
        "excess": {"value": mean(gaps), "interval": [round(x, 3) for x in interval(gaps)]}
        if gaps else None,
    }  # fmt: skip


def summary_rows(rows: list[dict], others: int = 0) -> list[dict]:
    """Return the count row and the band summaries, pooled, by model, by depth and by layer.

    Args:
        rows: The pole rows.
        others: The count of VERIFIED units that are not neuron poles.

    Returns:
        The summary rows, in that order.
    """
    out: list[dict] = [{"table": "count", "poles": len(rows), "other_units_left_out": others}]
    groups: list[tuple[str, str, list[dict]]] = [("all", "all", rows)]
    for model in sorted({r["model"] for r in rows}):
        groups.append(("model", model, [r for r in rows if r["model"] == model]))
    for name in DEPTHS:
        groups.append(("depth", name, [r for r in rows if r["depth"] == name]))
    for model, layer in sorted({(r["model"], r["layer"]) for r in rows}):
        members = [r for r in rows if r["model"] == model and r["layer"] == layer]
        groups.append(("layer", f"{model}/L{layer}", members))
    for by, group, members in groups:
        if members:
            out.extend(group_row(members, kind, by, group) for kind in KINDS)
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
        sys.exit("no VERIFIED record keeps band scores")
    rows.sort(key=lambda r: r["slug"])
    summary = summary_rows(rows, others)
    out.write_text("".join(json.dumps(r) + "\n" for r in [*summary, *rows]))
    for row in summary:
        if row["table"] == "count" or row["by"] in ("all", "model", "depth"):
            click.echo(json.dumps(row))
    click.echo(f"wrote {len(summary)} summary rows and {len(rows)} pole rows → {out}")


if __name__ == "__main__":
    main()
