"""Registry coverage for the site: each model's newest `open-interpretability coverage` run.

``openinterpretability/coverage.py`` measures coverage, which needs the model. This module only
reads the rows that the command wrote, so the site build needs no model and no torch.
"""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_ROWS = Path("docs/analyses/registry-coverage.jsonl")


def load_rows(path: Path = DEFAULT_ROWS) -> dict[str, list[dict]]:
    """Each model's newest run in ``path``, as ``{model: [rows by layer]}``. Empty if missing.

    Args:
        path: Path to the JSONL file written by ``open-interpretability coverage``.

    Returns:
        Mapping from model name to the latest run's rows, sorted by layer index.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     p = Path(tmp) / "cov.jsonl"
        ...     _ = p.write_text('{"model": "m", "date": "2026-01-02", "layer": 0}')
        ...     load_rows(p)
        {'m': [{'model': 'm', 'date': '2026-01-02', 'layer': 0}]}
    """
    path = Path(path)
    if not path.exists():
        return {}
    newest: dict[str, str] = {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in rows:
        newest[row["model"]] = max(newest.get(row["model"], ""), row["date"])
    out: dict[str, list[dict]] = {}
    for row in rows:
        if row["date"] == newest[row["model"]]:
            out.setdefault(row["model"], []).append(row)
    return {m: sorted(rs, key=lambda r: r["layer"]) for m, rs in out.items()}


def model_summary(rows: list[dict]) -> dict:
    """Loss-weighted shares over a model's layers, for the VERIFIED poles and for random ones.

    Args:
        rows: Per-layer coverage rows from one model's coverage run.

    Returns:
        Summary dict with loss rise, pole counts, and recovered shares across layers.

    Examples:
        >>> row = {
        ...     "model": "m", "date": "2026-01-02", "layer": 0, "width": 4, "verified_poles": 2,
        ...     "loss_clean": 1.0, "loss_ablated": 3.0, "loss_kept_verified": 2.0,
        ...     "recovered_random": 0.25,
        ... }
        >>> model_summary([row])["recovered"]
        0.5
    """
    rise = sum(r["loss_ablated"] - r["loss_clean"] for r in rows)
    kept = sum(r["loss_ablated"] - r.get("loss_kept_verified", r["loss_ablated"]) for r in rows)
    rand = sum(
        (r.get("recovered_random") or 0.0) * (r["loss_ablated"] - r["loss_clean"]) for r in rows
    )
    return {
        "rise": rise,
        "model": rows[0]["model"],
        "date": rows[0]["date"],
        "layers": len(rows),
        "verified_poles": sum(r["verified_poles"] for r in rows),
        "poles": sum(2 * r["width"] for r in rows),
        "recovered": kept / rise if rise > 0 else None,
        "recovered_random": rand / rise if rise > 0 else None,
    }


def coverage_view(rows_by_model: dict[str, list[dict]]) -> dict[str, dict]:
    """Each model's coverage for its pages, keyed by model name (#3837).

    A view has the ``summary`` (:func:`model_summary`), and the run's ``corpus`` and ``version``.
    It also has the ``layers``: each row merged with its own :func:`model_summary`. So a
    layer's ``rise``, ``recovered`` and ``recovered_random`` follow the model's rule.

    Args:
        rows_by_model: Latest coverage rows per model, as returned by :func:`load_rows`.

    Returns:
        Mapping from model name to its summary, corpus, package version, and per-layer views.

    Examples:
        >>> row = {
        ...     "model": "m", "date": "2026-01-02", "layer": 0, "width": 4, "verified_poles": 2,
        ...     "loss_clean": 1.0, "loss_ablated": 3.0, "loss_kept_verified": 2.0,
        ...     "recovered_random": 0.25, "corpus": "c", "openinterpretability": "0.7.0",
        ... }
        >>> view = coverage_view({"m": [row]})
        >>> (view["m"]["corpus"], len(view["m"]["layers"]), view["m"]["summary"]["recovered"])
        ('c', 1, 0.5)
    """
    out = {}
    for model, rows in rows_by_model.items():
        if not rows:
            continue
        layers = [r | model_summary([r]) for r in rows]
        out[model] = {
            "summary": model_summary(rows),
            "corpus": rows[0].get("corpus"),
            "version": rows[0].get("openinterpretability"),
            "layers": layers,
        }
    return out
