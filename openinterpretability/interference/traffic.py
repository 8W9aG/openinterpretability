"""The traffic map's prediction for a change, for the interference report (#5231, #13534).

The traffic map (``papers/traffic-map/``, :file:`scripts/traffic_map.py`) gives each site
a traffic score. A site is one neuron's write column of ``mlp.W_out``, or one head's
columns of ``attn.W_O``. The prediction for a change is the first-order sum over the sites:

    predicted = Σ_s traffic(s) · ‖ΔW_s‖

Here ΔW_s is the change to the columns of site s. One report gives one prediction. The
Spearman correlation of the prediction with the flips is over many reports, in
:file:`scripts/fix_paper_results.py`.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

MAP_NAME = "papers/traffic-map/results.jsonl"  # the map, from the repository root
MAP = Path(__file__).parents[2] / MAP_NAME
TARGET = re.compile(r"blocks\.(\d+)\.(mlp\.W_out|attn\.W_O)$")
PARTS = {"mlp.W_out": "W_out", "attn.W_O": "W_O"}  # a target's part in the graph
TOP_SITES = 10  # the sites with the largest contribution that the summary lists


def site_traffic(rows: list[dict]) -> dict[tuple[int, str], list[tuple[slice, float]]]:
    """Each changed parameter's sites, as column slices with their traffic.

    Args:
        rows: The traffic map's rows. Its ``site`` rows are read.

    Returns:
        ``(layer, target)`` to ``[(columns, traffic)]``, where ``target`` is ``mlp.W_out``
        or ``attn.W_O``.

    Examples:
        >>> s = {"table": "site", "kind": "head", "layer": 2, "start": 64, "stop": 128,
        ...      "traffic": 0.5}
        >>> site_traffic([s])[(2, "attn.W_O")]
        [(slice(64, 128, None), 0.5)]
    """
    out: dict[tuple[int, str], list[tuple[slice, float]]] = defaultdict(list)
    for r in rows:
        if r.get("table") == "site":
            target = "mlp.W_out" if r["kind"] == "mlp" else "attn.W_O"
            out[(r["layer"], target)].append((slice(r["start"], r["stop"]), r["traffic"]))
    return dict(out)


def contributions(deltas: list[tuple[str, object]], sites: dict) -> list[dict]:
    """Each site's change and its contribution, ``traffic · ‖ΔW_s‖``, in site order.

    Args:
        deltas: ``(target, ΔW)`` pairs, with ΔW of shape ``[out, in]``.
        sites: The sites of :func:`site_traffic`.

    Raises:
        ValueError: A target is not an MLP write or a head output.

    Returns:
        One dict for each site of each target, with ``target``, ``start``, ``stop``,
        ``traffic``, ``change`` (‖ΔW_s‖) and ``contribution``.

    Examples:
        >>> import torch
        >>> d = torch.zeros(2, 2); d[:, 1] = torch.tensor([3.0, 4.0])
        >>> s = {(0, "mlp.W_out"): [(slice(0, 1), 1.0), (slice(1, 2), 2.0)]}
        >>> [c["contribution"] for c in contributions([("blocks.0.mlp.W_out", d)], s)]
        [0.0, 10.0]
    """
    out = []
    for target, delta in deltas:
        match = TARGET.match(target)
        if match is None:
            raise ValueError(f"no traffic for target {target!r}")
        for columns, traffic in sites[(int(match[1]), match[2])]:
            norm = float(delta[:, columns].norm())
            out.append({"target": target, "start": columns.start, "stop": columns.stop,
                        "traffic": traffic, "change": norm,
                        "contribution": traffic * norm})  # fmt: skip
    return out


def predicted(deltas: list[tuple[str, object]], sites: dict) -> tuple[float, float]:
    """The traffic map's prediction for a set of weight changes, and their size.

    Args:
        deltas: ``(target, ΔW)`` pairs, with ΔW of shape ``[out, in]``.
        sites: The sites of :func:`site_traffic`. :func:`contributions` refuses a target
            that is not an MLP write or a head output.

    Returns:
        ``(Σ_s traffic(s) · ‖ΔW_s‖, Σ_s ‖ΔW_s‖)`` over the sites.

    Examples:
        >>> import torch
        >>> d = torch.zeros(2, 4); d[:, 1] = torch.tensor([3.0, 4.0])
        >>> s = {(0, "mlp.W_out"): [(slice(i, i + 1), float(i)) for i in range(4)]}
        >>> predicted([("blocks.0.mlp.W_out", d)], s)
        (5.0, 5.0)
    """
    score = size = 0.0
    for c in contributions(deltas, sites):
        score += c["contribution"]
        size += c["change"]
    return score, size


def load(model_name: str, path: Path | None = None) -> dict | None:
    """The map's sites, if the map at ``path`` is for ``model_name``.

    Args:
        model_name: The report's base model, such as ``EleutherAI/pythia-70m``.
        path: The map's ``results.jsonl``. ``None`` reads :data:`MAP`.

    Returns:
        The sites of :func:`site_traffic`, or ``None`` when the file is missing (an
        installed package has no ``papers/``) or its ``base`` rows name another model.

    Examples:
        >>> load("m", Path("no-such-map.jsonl")) is None
        True
    """
    path = MAP if path is None else path
    if not path.is_file():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    models = {r.get("model") for r in rows if r.get("table") == "base"}
    return site_traffic(rows) if models == {model_name} else None


def side_deltas(base_columns: dict, side_columns: dict) -> list[tuple[str, object]]:
    """``(target, ΔW)`` for each target that the side changes against the base.

    Args:
        base_columns: ``target`` to the base's output columns, ``[d_model, in]``.
        side_columns: ``target`` to the side's output columns, with the same keys.

    Returns:
        The pairs, in the order of ``base_columns``, without the targets that do not move.

    Examples:
        >>> import torch
        >>> b = {"blocks.0.mlp.W_out": torch.zeros(1, 2), "blocks.0.attn.W_O": torch.ones(1, 1)}
        >>> s = {"blocks.0.mlp.W_out": torch.eye(1, 2), "blocks.0.attn.W_O": torch.ones(1, 1)}
        >>> [(t, d.tolist()) for t, d in side_deltas(b, s)]
        [('blocks.0.mlp.W_out', [[1.0, 0.0]])]
    """
    out = []
    for target, base in base_columns.items():
        delta = side_columns[target] - base
        if bool(delta.any()):
            out.append((target, delta))
    return out


def side_summary(deltas: list[tuple[str, object]], sites: dict, top: int = 0) -> dict:
    """One side's prediction, the size of its change and its changed sites.

    Args:
        deltas: The side's ``(target, ΔW)`` pairs, from :func:`side_deltas`.
        sites: The sites of :func:`site_traffic`.
        top: How many sites, by contribution, to list under ``top``. ``0`` lists none.

    Returns:
        ``predicted``, ``change_norm`` and ``sites_changed``, and ``top`` when ``top > 0``.

    Examples:
        >>> import torch
        >>> d = torch.zeros(2, 2); d[:, 1] = torch.tensor([3.0, 4.0])
        >>> s = {(0, "mlp.W_out"): [(slice(0, 1), 1.0), (slice(1, 2), 2.0)]}
        >>> out = side_summary([("blocks.0.mlp.W_out", d)], s, top=1)
        >>> (out["predicted"], out["change_norm"], out["sites_changed"], len(out["top"]))
        (10.0, 5.0, 1, 1)
    """
    each = contributions(deltas, sites)
    out = {"predicted": round(sum(c["contribution"] for c in each), 8),
           "change_norm": round(sum(c["change"] for c in each), 8),
           "sites_changed": sum(c["change"] > 0 for c in each)}  # fmt: skip
    if top:
        moved = [c for c in each if c["change"] > 0]
        ranked = sorted(moved, key=lambda c: c["contribution"], reverse=True)[:top]
        out["top"] = [{k: round(v, 8) if isinstance(v, float) else v for k, v in c.items()}
                      for c in ranked]  # fmt: skip
    return out


__all__ = ["MAP", "MAP_NAME", "TARGET", "contributions", "load", "predicted", "side_deltas",
           "side_summary", "site_traffic"]  # fmt: skip
