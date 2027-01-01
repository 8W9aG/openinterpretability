"""Fit the float32 floor of each layer to the attention scores its MLP sees (#8595).

A float32 rounding of an attention score of size S is about S × 2⁻²⁴. The rule under
test is that the largest float32 move of a layer's neuron records is at most
``c × S × 2⁻²⁴``. S is the largest attention score that the layer's MLP sees. It is
``mlp_sees`` in the ``scores`` rows of ``scripts/float32_sensitivity.py``. This script
joins those rows with the record moves of ``scripts/neuron_float32_floor.py``. It
prints one row per model and layer with the ratio ``move / (S × 2⁻²⁴)``, then one
summary row per model.

``--floors`` adds the floor that ``reproduce`` computes for each layer
(``harness.float32_floor.float32_floors``), and whether it covers the layer's excess.
``--probe MODEL`` writes those floors, one row per model.

    uv run python scripts/float32_floor_fit.py --probe EleutherAI/pythia-70m \\
        --probe openai-community/gpt2 > docs/analyses/float32-floor-probe.jsonl
    uv run python scripts/float32_floor_fit.py \\
        --scores docs/analyses/float32-floor-fit.jsonl \\
        --records docs/analyses/float32-floor-records.jsonl \\
        --floors docs/analyses/float32-floor-probe.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable
from pathlib import Path

from openinterpretability.harness.runtime.float32_floor import FLOAT32_STEP
from openinterpretability.reproduce import DEFAULT_TOLERANCE

# The record columns that measure float32 rounding on one machine. ``remeasured_vs_recorded``
# is left out: a record in a 16-bit dtype moves more for another reason.
MOVE_COLUMNS = ("float32_vs_float64", "one_vs_default_threads")
_LAYER = re.compile(r"/L(\d+)/")


def record_moves(rows: Iterable[dict]) -> dict[tuple[str, int], dict[str, float]]:
    """The largest float32 move of each model's layer, and its largest excess.

    A record's excess is its move less the part of the tolerance that its scale allows
    (``DEFAULT_TOLERANCE.atol × scale``), and never less than 0. The floor must cover
    the excess, not the whole move.

    Args:
        rows: The rows of ``scripts/neuron_float32_floor.py``.
    """
    moves: dict[tuple[str, int], dict[str, float]] = {}
    for row in rows:
        layer = int(_LAYER.search(row["record"]).group(1))
        move = max(row[c] for c in MOVE_COLUMNS)
        excess = max(0.0, move - DEFAULT_TOLERANCE.atol * row["scale"])
        old = moves.setdefault((row["model"], layer), {"move": 0.0, "excess": 0.0})
        old["move"], old["excess"] = max(old["move"], move), max(old["excess"], excess)
    return moves


def scores_seen(rows: Iterable[dict]) -> dict[str, list[float]]:
    """Each model's ``mlp_sees`` list, from the ``scores`` rows.

    Args:
        rows: The rows of ``scripts/float32_sensitivity.py``.
    """
    return {r["model"]: r["mlp_sees"] for r in rows if r["kind"] == "scores"}


def fit(
    seen: dict[str, list[float]],
    moves: dict[tuple[str, int], dict[str, float]],
    floors: dict[str, list[float]] | None = None,
) -> list[dict]:
    """One row per model and layer that has records, in model and layer order.

    ``ratio`` is ``move / (S × 2⁻²⁴)`` and ``excess_ratio`` is ``excess / (S × 2⁻²⁴)``.
    Both are None when the layer's MLP sees no attention (layer 0 of a parallel block).
    With ``floors``, ``floor`` is the layer's computed floor and ``covered`` says
    whether it is at least the excess. Both are None for a model with no floors.

    Args:
        seen: Each model's largest score seen by each layer's MLP.
        moves: The largest record move of each model's layer.
        floors: Each model's computed floor of each layer, or None.
    """
    rows = []
    for (model, layer), m in sorted(moves.items()):
        if model not in seen:
            continue
        # The size of one float32 rounding of the largest score that the MLP sees.
        unit = seen[model][layer] * FLOAT32_STEP
        floor = (floors or {}).get(model, [None] * (layer + 1))[layer]
        rows.append(
            {
                "model": model,
                "layer": layer,
                "scores_seen": seen[model][layer],
                "unit": unit,
                "move": m["move"],
                "excess": m["excess"],
                "ratio": m["move"] / unit if unit else None,
                "excess_ratio": m["excess"] / unit if unit else None,
                "floor": floor,
                "covered": None if floor is None else m["excess"] <= floor,
            }
        )
    return rows


def summary(rows: list[dict]) -> list[dict]:
    """One row per model: its largest ratios, move, excess and unit.

    Args:
        rows: The rows of :func:`fit`.
    """
    out: dict[str, dict] = {}
    for row in rows:
        s = out.setdefault(
            row["model"],
            {
                "model": row["model"],
                "layers": 0,
                "max_ratio": 0.0,
                "max_excess_ratio": 0.0,
                "max_move": 0.0,
                "max_excess": 0.0,
                "max_unit": 0.0,
                "uncovered": 0,
            },
        )
        # A layer is uncovered only when its floor is known and is less than its excess.
        s["layers"] += 1
        s["uncovered"] += row["covered"] is False
        for key in ("move", "excess", "unit", "ratio", "excess_ratio"):
            if row[key] is not None:
                s[f"max_{key}"] = max(s[f"max_{key}"], row[key])
    return list(out.values())


def probe_floors(model_name: str) -> dict:
    """The floor row of one model: the floor that ``reproduce`` computes for each layer.

    Args:
        model_name: The model's Hugging Face name.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.harness.runtime.float32_floor import float32_floors

    runner = _load_runner(model_name, "cpu", "float32", None, None)
    return {"model": model_name, "floors": float32_floors(runner)}


def _read(paths: Iterable[Path]) -> list[dict]:
    """The JSON rows of every file in ``paths``.

    Args:
        paths: The JSON-lines files to read.
    """
    return [json.loads(line) for p in paths for line in p.read_text().splitlines() if line]


def main() -> None:
    """Print the fit rows, then the summary rows, one JSON row a line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scores", type=Path, action="append", default=[])
    parser.add_argument("--records", type=Path, action="append", default=[])
    parser.add_argument("--floors", type=Path, action="append", default=[])
    parser.add_argument(
        "--probe", action="append", default=[], help="print this model's computed floors"
    )
    args = parser.parse_args()
    if args.probe:
        for model_name in args.probe:
            print(json.dumps(probe_floors(model_name)), flush=True)
        return
    if not (args.scores and args.records):
        parser.error("give --scores and --records, or --probe")
    floors = {r["model"]: r["floors"] for r in _read(args.floors)}
    rows = fit(scores_seen(_read(args.scores)), record_moves(_read(args.records)), floors)
    for row in rows + summary(rows):
        print(json.dumps(row))


if __name__ == "__main__":
    main()
