"""Write the results of papers/unseen-neuron-types from the analyses of #3542 and #8465.

The sources are three files in ``docs/analyses/``. ``unseen-types.json`` holds the species
richness. ``unseen-clusters.json`` holds the clusters of example text. ``unseen-coactivation.json``
holds the clusters of co-activation (#8465). This script runs no model.

Run:

    uv run python scripts/unseen_paper.py
"""

from __future__ import annotations

import json
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs" / "analyses"
OUT = Path(__file__).resolve().parents[1] / "papers" / "unseen-neuron-types" / "results.jsonl"


def classic_chao1(observed: int, f1: int, f2: int, draws: int) -> float:
    """The Chao1 estimate in the form that Chao and Jost (2012) give for ``f2 > 0``.

    Args:
        observed: The kinds seen.
        f1: The kinds seen once.
        f2: The kinds seen twice.
        draws: The number of draws.

    Returns:
        The estimate. With no doubleton it is the bias-corrected form that they give for
        ``f2 == 0``, which also holds when ``f2 > 0`` in ``unseen_types.chao1``.

    Examples:
        >>> round(classic_chao1(10, 4, 2, 101), 4)  # 10 + 100/101 * 16 / 4
        13.9604
        >>> round(classic_chao1(10, 4, 0, 101), 4)  # 10 + 100/101 * 4 * 3 / 2
        15.9406
    """
    if f2 > 0:
        return observed + (draws - 1) / draws * f1 * f1 / (2 * f2)
    return observed + (draws - 1) / draws * f1 * (f1 - 1) / 2


def estimate_row(level: str, sample: str, entry: dict) -> dict:
    """One row of estimates for one sample.

    Args:
        level: ``coarse`` or ``fine``.
        sample: The sample's name: ``all``, ``verified`` or a model, with a third of its layers.
        entry: The sample's entry in ``unseen-types.json``.

    Returns:
        The row, with the draws, the kinds seen, the singletons and doubletons, the Chao1
        estimate and its interval, and the coverage.

    Examples:
        >>> chao = {"observed": 3, "f1": 1, "f2": 0, "estimate": 3.5, "low": 3.1, "high": 5.0}
        >>> estimate_row("fine", "all", {"draws": 9, "coverage": 0.9, "chao1": chao})["f1"]
        1
    """
    chao = entry["chao1"]
    return {
        "table": "estimate", "level": level, "sample": sample, "draws": entry["draws"],
        "observed": chao["observed"], "f1": chao["f1"], "f2": chao["f2"],
        "chao1": chao["estimate"], "low": chao["low"], "high": chao["high"],
        "chao1_classic": classic_chao1(chao["observed"], chao["f1"], chao["f2"], entry["draws"]),
        "coverage": entry["coverage"],
    }  # fmt: skip


def rows(types: dict, clusters: dict, coactivation: dict) -> list[dict]:
    """Every row of the paper's results.

    Args:
        types: The content of ``unseen-types.json``.
        clusters: The content of ``unseen-clusters.json``.
        coactivation: The content of ``unseen-coactivation.json``.

    Returns:
        The ``estimate``, ``curve``, ``cluster_summary``, ``cluster``, ``coactivation_summary``
        and ``coactivation`` rows, in that order.

    Examples:
        >>> chao = {"observed": 3, "f1": 0, "f2": 0, "estimate": 3.0, "low": 3.0, "high": 3.0}
        >>> sample = {"draws": 9, "coverage": 1.0, "chao1": chao, "curve": [[9, 3.0]]}
        >>> part = {"all": sample, "verified": sample}
        >>> [r["table"] for r in rows({"coarse": part, "fine": part}, {"clusters": []},
        ...                          {"clusters": []})][-1]
        'coactivation_summary'
    """
    out = []
    for level in ("coarse", "fine"):
        part = types[level]
        for sample in ("all", "verified"):
            out.append(estimate_row(level, sample, part[sample]))
        for name, entry in part.get("by_group", {}).items():
            out.append(estimate_row(level, name.replace(" | ", ", "), entry))
        for sample in ("all", "verified"):
            for draws, kinds in part[sample]["curve"]:
                out.append({"table": "curve", "level": level, "sample": sample,
                            "draws": draws, "kinds": kinds})  # fmt: skip
    out.append({
        "table": "cluster_summary", "codebook": types.get("codebook"),
        "orders": types.get("orders"),
        **{k: v for k, v in clusters.items() if k != "clusters"},
    })  # fmt: skip
    for cluster in clusters["clusters"]:
        out.append({"table": "cluster", **cluster})
    out.append({"table": "coactivation_summary",
                **{k: v for k, v in coactivation.items() if k != "clusters"}})  # fmt: skip
    for cluster in coactivation["clusters"]:
        out.append({"table": "coactivation", **cluster})
    return out


def main() -> None:
    """Write ``results.jsonl`` of the paper."""
    types = json.loads((DOCS / "unseen-types.json").read_text(encoding="utf-8"))
    clusters = json.loads((DOCS / "unseen-clusters.json").read_text(encoding="utf-8"))
    co = json.loads((DOCS / "unseen-coactivation.json").read_text(encoding="utf-8"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        for row in rows(types, clusters, co):
            handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
