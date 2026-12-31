"""Explore draws weighted towards poles with a low active share (issue #8948).

Random-draw poles that are active on under 1% of their scan's tokens verify more often.
Poles active on 10% or more verify less (34% against 10%, records since 2026-11-20).
So a share of explore draws (``[tool.openinterpretability] low_share_draws``) picks a
neuron pole from the model's cached layer scans (``harness/layer_cache``). Its weight
falls as the pole's active share rises. These draws record ``selection: attribution``,
as the effect-weighted draws do (``planner_effects``). The registry statistics count
only ``random`` draws as a uniform sample, so they do not change. A model with no cached
layer always draws uniformly.

The weight is ``1 / sqrt(max(share, SHARE_FLOOR))``. A pole under 1% gets about 3.2
times the weight of a pole at 10%. That is near the ratio of the two verify rates. Every
free pole keeps a weight above 0, so the draw is a weight and not a filter. A dead pole
has no token at or above the line, or a maximum of 0 or less. It gets the median weight
of the layer's live poles, so the draw does not favour dead units.
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
from pathlib import Path

import numpy as np

DEFAULT_LOW_SHARE_DRAWS = 0.25  # of explore draws; [tool.openinterpretability] overrides it
SHARE_FLOOR = 0.01  # shares below this get the same weight
SHARES_FILE = "active_shares.json"  # next to an entry's meta.json
POLES = ("positive", "negative")
_ROWS_PER_CHUNK = 16384


def low_share_draws(pyproject: Path) -> float:
    """Return ``[tool.openinterpretability] low_share_draws``, or the default.

    Args:
        pyproject: The project's ``pyproject.toml``.

    Returns:
        The share of explore draws to weight, from 0 to 1.
    """
    from openinterpretability.planning.planner import _config

    return float(_config(pyproject).get("low_share_draws", DEFAULT_LOW_SHARE_DRAWS))


def pole_shares(acts: np.ndarray, counted: np.ndarray, threshold: float) -> dict[str, list]:
    """Each neuron's active share per pole, over the counted rows of ``acts`` ``[rows, width]``.

    A pole's share is the fraction of counted rows where its signed activation is at least
    ``threshold`` times its maximum. The share is None when that maximum is 0 or less: the
    pole is dead.

    Args:
        acts: The activations, ``[rows, width]``. Indexing it with row numbers gives floats.
        counted: Per row, True when the scan counted the token.
        threshold: The active line, as a fraction of the pole's maximum.

    Returns:
        Per pole, a list with each neuron's active share, or None for a dead pole.

    Example:
        >>> acts = np.array([[4.0, -1.0], [0.0, -1.0], [9.0, 9.0]])
        >>> pole_shares(acts, np.array([True, True, False]), 0.25)
        {'positive': [0.5, None], 'negative': [None, 1.0]}
    """
    rows = np.flatnonzero(np.asarray(counted, dtype=bool))
    width = acts.shape[1]
    top = {pole: np.full(width, -np.inf) for pole in POLES}
    # A step of 1 would give the same maxima, only slower.
    for start in range(0, len(rows), _ROWS_PER_CHUNK):  # pragma: no mutate, equivalent
        block = np.asarray(acts[rows[start : start + _ROWS_PER_CHUNK]])
        top["positive"] = np.maximum(top["positive"], block.max(axis=0))
        top["negative"] = np.maximum(top["negative"], (-block).max(axis=0))
    hits = {pole: np.zeros(width) for pole in POLES}
    for start in range(0, len(rows), _ROWS_PER_CHUNK):
        block = np.asarray(acts[rows[start : start + _ROWS_PER_CHUNK]])
        hits["positive"] += (block >= threshold * top["positive"]).sum(axis=0)
        hits["negative"] += (-block >= threshold * top["negative"]).sum(axis=0)
    return {
        pole: [float(hits[pole][n]) / len(rows) if top[pole][n] > 0 else None for n in range(width)]
        for pole in POLES
    }


def entry_shares(entry, threshold: float) -> dict[str, list]:
    """Return the entry's active shares per pole, computed once and then read from its folder.

    Args:
        entry: A ``layer_cache.Entry``.
        threshold: The active line, as a fraction of the pole's maximum.

    Returns:
        Per pole, a list with each neuron's active share, or None for a dead pole.
    """
    path = entry.path / SHARES_FILE
    try:
        stored = json.loads(path.read_text())
        if stored["threshold"] == threshold:
            return stored["shares"]
    except (OSError, ValueError, KeyError):
        pass
    shares = pole_shares(_Activations(entry), entry.rows("counted"), threshold)
    tmp = path.with_name(f".{SHARES_FILE}.{os.getpid()}")
    tmp.write_text(json.dumps({"threshold": threshold, "shares": shares}))
    tmp.replace(path)  # atomic: a parallel draw reads a whole file or none
    return shares


class _Activations:
    """An entry's activations as float32 rows, also when it stores bfloat16 bits."""

    def __init__(self, entry) -> None:
        """Wrap one entry.

        Args:
            entry: A ``layer_cache.Entry``.
        """
        self.entry = entry
        self.shape = (entry.meta["rows"], entry.meta["width"])

    def __getitem__(self, rows) -> np.ndarray:
        """Return the activations of these rows as float32, ``[len(rows), width]``.

        Args:
            rows: Row numbers, as numpy indexes them.
        """
        return self.entry._tensor(np.asarray(self.entry.acts()[rows])).float().numpy()


def layer_entries(cache, model: str) -> dict[int, object]:
    """Return, per cached layer of ``model``, the entry with the most rows (the corpus scan).

    Args:
        cache: A ``layer_cache.LayerCache``.
        model: The model's Hub name.

    Returns:
        The entries by layer number.
    """
    best: dict[int, object] = {}
    for entry in cache.entries():  # oldest first, so a tie goes to the newest
        fields = entry.meta["fields"]
        if fields["model"] != model:
            continue
        layer = fields["layer"]
        if layer not in best or entry.meta["rows"] >= best[layer].meta["rows"]:
            best[layer] = entry
    return best


def share_weight(share: float) -> float:
    """Return the draw weight of a live pole.

    Args:
        share: The pole's active share, above 0.

    Returns:
        The weight, from 1 (share 1) to 10 (share at or below the floor).

    Example:
        >>> share_weight(0.0001), share_weight(0.25), share_weight(1.0)
        (10.0, 2.0, 1.0)
    """
    return 1.0 / math.sqrt(max(share, SHARE_FLOOR))


def layer_rows(layer: int, shares: dict[str, list]) -> list[dict]:
    """Return one row per pole of the layer, with its share and weight.

    A dead pole gets the median weight of the live poles, or 1 when no pole is live.

    Args:
        layer: The layer.
        shares: Per pole, each neuron's active share, or None for a dead pole.

    Returns:
        Dicts with ``layer``, ``neuron``, ``pole``, ``share`` and ``weight``.

    Example:
        >>> rows = layer_rows(3, {"positive": [0.25, None], "negative": [1.0, None]})
        >>> [(r["neuron"], r["pole"], r["weight"]) for r in rows]
        [(0, 'positive', 2.0), (1, 'positive', 1.5), (0, 'negative', 1.0), (1, 'negative', 1.5)]
    """
    rows = [
        {"layer": layer, "neuron": n, "pole": pole, "share": share}
        for pole in POLES
        for n, share in enumerate(shares[pole])
    ]
    live = [share_weight(r["share"]) for r in rows if r["share"] is not None]
    median = statistics.median(live) if live else 1.0
    for r in rows:
        r["weight"] = median if r["share"] is None else share_weight(r["share"])
    return rows


def weighted_row(rng: random.Random, model: str, rows: list[dict], taken: set[str]):
    """Return a row drawn by weight, or None when every pole is taken.

    Args:
        rng: The planner's random generator.
        model: The model's Hub name.
        rows: The rows from ``layer_rows``.
        taken: The studied slugs and the claim keys of open PRs.

    Returns:
        One of ``rows``, or None.

    Example:
        >>> rows = layer_rows(0, {"positive": [0.5], "negative": [0.5]})
        >>> taken = {"toy--model/L0/N0-positive"}
        >>> weighted_row(random.Random(0), "toy/model", rows, taken)["pole"]
        'negative'
        >>> weighted_row(random.Random(0), "toy/model", rows[:1], taken) is None
        True
    """
    from openinterpretability.planning.planner import claim_key
    from openinterpretability.planning.planner_effects import unit_slug

    free = [r for r in rows if not {(s := unit_slug(model, r)), claim_key(s)} & taken]
    if not free:
        return None
    return rng.choices(free, weights=[r["weight"] for r in free], k=1)[0]


def share_draw(rng: random.Random, model: str, pyproject: Path, taken: set[str], window):
    """An explore Candidate weighted towards a low active share, or None for a uniform draw.

    It takes one draw from ``rng`` for the share, and one more if it weights.

    Args:
        rng: The planner's random generator.
        model: The model's Hub name.
        pyproject: The project's ``pyproject.toml``.
        taken: The studied slugs and the claim keys of open PRs.
        window: The model's scan window in tokens, or None.

    Returns:
        An explore ``Candidate`` that names its pole, or None.
    """
    from openinterpretability.core.schemas import ReviewPolicy
    from openinterpretability.harness.layer_cache import LayerCache
    from openinterpretability.planning.planner import SKILLS, Candidate, _audit_options
    from openinterpretability.planning.planner_effects import unit_slug

    if rng.random() >= low_share_draws(pyproject):
        return None
    # The cache is local to this machine, so the poles a draw can take differ between
    # machines. That is why these draws record attribution, not random.
    cache = LayerCache.default()
    entries = layer_entries(cache, model) if cache is not None else {}
    threshold = ReviewPolicy().activation_threshold
    rows = [
        row
        for layer, entry in sorted(entries.items())
        for row in layer_rows(layer, entry_shares(entry, threshold))
    ]
    row = weighted_row(rng, model, rows, taken)
    if row is None:
        return None
    audit = (
        f"open-interpretability audit --model {model} --layer {row['layer']} "
        f"--neuron {row['neuron']} --pole {row['pole']} --selection attribution"
    ) + (f" --window-tokens {window}" if window else "")
    share = "dead" if row["share"] is None else f"{row['share']:.2%}"
    return Candidate(
        kind="explore",
        model=model,
        weight=0.0,
        rationale=f"new pole drawn towards a low active share ({share} in the cached scan, "
        f"weight {row['weight']:.2f} over {len(rows)} poles in {len(entries)} cached layers); "
        "selection attribution, so it doesn't count towards registry statistics",
        commands=[audit],
        slug=unit_slug(model, row),
        skills=SKILLS["explore"],
        layer=row["layer"],
        audit=_audit_options([audit]),
    )
