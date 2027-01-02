"""Sampling of unstudied live neuron poles for the agent-family comparison."""

from __future__ import annotations

import json
import random
from pathlib import Path

from agent_family_common import MODELS, NUMBER, SEED, UNITS_PER_MODEL


def studied_neurons(wiki: Path, slug: str) -> set[tuple[int, int]]:
    """Return the (layer, neuron) pairs that already have a record, stop or draw.

    Args:
        wiki: Registry root.
        slug: Model folder name, such as ``EleutherAI--pythia-70m``.

    Returns:
        The studied neurons of the model.
    """
    found: set[tuple[int, int]] = set()
    for kind in ("experiments", "stops", "draws"):
        for path in (wiki / kind / slug).glob("L*/N*-*"):
            match = NUMBER.search(path.as_posix())
            if match:
                found.add((int(match.group(1)), int(match.group(2))))
    return found


def sample_units(
    sweeps: Path,
    wiki: Path,
    seed: int = SEED,
    per_model: int = UNITS_PER_MODEL,
    models: tuple[str, ...] = MODELS,
) -> list[dict]:
    """Draw a deterministic stratified sample of unstudied live neuron poles.

    A pole is live when its sweep has ``max_activation > 0`` and ``active_share < 0.5``. A
    neuron is unstudied when it has no experiment, stop or draw in ``wiki``.

    Args:
        sweeps: Folder with ``<model>.jsonl`` sweep files.
        wiki: Registry root.
        seed: Random seed.
        per_model: Units to draw from each model.
        models: Models to sample from.

    Returns:
        One row per unit, in model and draw order.

    Raises:
        ValueError: A sweep has fewer live unstudied units than requested.
    """
    out = []
    for index, model in enumerate(models):
        slug = model.replace("/", "--")
        path = sweeps / f"{slug}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        # Exclude every neuron that already has a record, a stop or a draw record.
        studied = studied_neurons(wiki, slug)
        candidates = sorted(
            (
                row
                for row in rows
                if row.get("max_activation", 0) > 0
                and row.get("active_share", 1) < 0.5
                and (row["layer"], row["neuron"]) not in studied
            ),
            key=lambda row: (row["layer"], row["neuron"], row["pole"]),
        )
        if len(candidates) < per_model:
            raise ValueError(f"{model}: {len(candidates)} live unstudied poles < {per_model}")
        # Offset the seed by the model slot, so each model gets its own fixed draw.
        rng = random.Random(seed + index)
        for row in rng.sample(candidates, per_model):
            out.append(
                {
                    "model": model,
                    "slug": f"{slug}/L{row['layer']}/N{row['neuron']}-{row['pole']}",
                    "layer": row["layer"],
                    "neuron": row["neuron"],
                    "pole": row["pole"],
                    "active_share": row["active_share"],
                    "max_activation": row["max_activation"],
                }
            )
    return out
