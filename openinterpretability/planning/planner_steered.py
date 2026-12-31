"""Explore draws steered by the verify predictor's ranking (issue #3669).

The verify predictor (``scripts/verify_predictor.py``) ranks random neuron poles by their
chance of VERIFIED. The rank is better than chance, but the forecasts don't beat the base
rate. So these draws use its rank and not its probability.

A share of the explore draws that would otherwise be uniform is steered
(``[tool.openinterpretability] steered_draws``, default 0.5). A steered draw takes one cached
layer of the model (``harness/layer_cache``) at random. It ranks the layer's free poles, and
draws one of the top tenth at random.

The weights are in ``data/verify-predictor/draw-ranking.json``, which the predictor's script
writes. They use only the features that a cached layer scan gives for every pole at once. The
model and the depth are the same for each pole of a layer, so they can't change the rank.

These draws record ``selection: steered``. The registry statistics count only ``random``
draws as a uniform sample, so they do not change. A model with no cached layer, or a
repository with no weights, draws uniformly. The ranking leaves out the poles that an audit
would stop on. These are dead poles, and poles active on too much of the scan (default-on).
"""

from __future__ import annotations

import json
import math
import os
import random
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

DEFAULT_STEERED_DRAWS = 0.5  # of draws otherwise uniform; [tool.openinterpretability] overrides it
RANKING = Path("data") / "verify-predictor" / "draw-ranking.json"
TOP_SHARE = 0.1  # a steered draw takes one of this share of the layer's free poles
FEATURES_FILE = "steered_features.json"  # next to an entry's meta.json
FEATURES = ("token_r2", "position_r2", "active_share", "floor_share", "log_max_activation")
BINS = 30  # as in hook_helpers.activation_histogram, whose bins the predictor was fitted on
_ROWS_PER_CHUNK = 16384
_NO_VARIANCE = 1e-12  # as in confounds.ConfoundAccumulator: an R² is 0 at or below it
_FLAT_SPAN = 1e-6  # as in activation_histogram: the bins' span for a constant strength


def steered_draws(pyproject: Path) -> float:
    r"""Return ``[tool.openinterpretability] steered_draws``, or the default.

    Args:
        pyproject: The project's ``pyproject.toml``.

    Returns:
        The share of otherwise uniform explore draws to steer, from 0 to 1.

    Example:
        >>> path = getfixture("tmp_path") / "pyproject.toml"
        >>> _ = path.write_text("[tool.openinterpretability]\nsteered_draws = 0.2\n")
        >>> steered_draws(path)
        0.2
    """
    from openinterpretability.planning.planner import _config

    return float(_config(pyproject).get("steered_draws", DEFAULT_STEERED_DRAWS))


def _strengths(acts, rows: np.ndarray, sign: float) -> Iterator[np.ndarray]:
    """Yield the pole strengths of ``rows`` in chunks, as ``hook_helpers.pole_strength`` does.

    A strength is never below 0. So a token where the other pole is active counts as 0.

    Args:
        acts: The activations, ``[rows, width]``. Indexing it with row numbers gives floats.
        rows: The row numbers to read.
        sign: 1 for the positive poles, -1 for the negative poles.
    """
    for start in range(0, len(rows), _ROWS_PER_CHUNK):
        yield np.maximum(sign * np.asarray(acts[rows[start : start + _ROWS_PER_CHUNK]]), 0.0)


def explained_share(acts, rows: np.ndarray, groups: np.ndarray, sign: float) -> np.ndarray:
    """Return the share of each pole's variance that its groups' means explain (R²).

    Args:
        acts: The activations, ``[rows, width]``. Indexing it with row numbers gives floats.
        rows: The row numbers to read.
        groups: Per row of ``rows``, its group, such as its token or its position.
        sign: 1 for the positive poles, -1 for the negative poles.

    Returns:
        One R² per neuron, 0 where the variance is 0.

    Example:
        >>> acts = np.array([[1.0, 1.0], [1.0, 3.0], [3.0, 1.0], [3.0, 3.0]])
        >>> explained_share(acts, np.arange(4), np.array([7, 7, 9, 9]), 1.0).tolist()
        [1.0, 0.0]
    """
    _, index, counts = np.unique(groups, return_inverse=True, return_counts=True)
    group = torch.from_numpy(index)
    sums = torch.zeros(len(counts), acts.shape[1], dtype=torch.float64)
    square = 0.0
    start = 0
    for strengths in _strengths(acts, rows, sign):
        block = torch.from_numpy(strengths).double()
        sums.index_add_(0, group[start : start + len(block)], block)
        start += len(block)
        square = square + (block**2).sum(0)
    mean_part = sums.sum(0) ** 2 / len(rows)
    total = square - mean_part
    between = (sums**2 / torch.from_numpy(counts)[:, None]).sum(0) - mean_part
    varies = total > _NO_VARIANCE  # pragma: no mutate, equivalent: only the line itself differs
    share = torch.where(varies, between / total, 0.0)
    return share.clamp(0.0, 1.0).numpy()


def histogram_shares(acts, rows: np.ndarray, sign: float, threshold: float) -> dict:
    """Return each pole's maximum, active share and floor share, as its histogram gives them.

    The scan's histogram has :data:`BINS` equal bins from the lowest strength to the
    highest. The active share counts the bins that start at or above ``threshold`` times the
    maximum. The floor share is the lowest bin's share.

    Args:
        acts: The activations, ``[rows, width]``. Indexing it with row numbers gives floats.
        rows: The row numbers to read.
        sign: 1 for the positive poles, -1 for the negative poles.
        threshold: The active line, as a fraction of the pole's maximum.

    Returns:
        ``max_activation``, ``active_share`` and ``floor_share``, an array each.

    Example:
        >>> acts = np.array([[0.0], [0.0], [1.0], [4.0]])
        >>> found = histogram_shares(acts, np.arange(4), 1.0, 0.25)
        >>> [float(found[k][0]) for k in ("max_activation", "active_share", "floor_share")]
        [4.0, 0.25, 0.5]
    """
    width = acts.shape[1]
    low, high = np.full(width, np.inf), np.full(width, -np.inf)
    for block in _strengths(acts, rows, sign):
        low, high = np.minimum(low, block.min(axis=0)), np.maximum(high, block.max(axis=0))
    span = np.where(high > low, high - low, _FLAT_SPAN)
    edges = low + span * (np.arange(BINS) / BINS)[:, None]  # [BINS, width], the lower edges
    active = edges >= threshold * high
    # The lowest edge of an active bin. No bin is active when every edge is below the line.
    line = np.where(active.any(axis=0), edges[active.argmax(axis=0), np.arange(width)], np.inf)
    above, floor = np.zeros(width), np.zeros(width)
    for block in _strengths(acts, rows, sign):
        above += (block >= line).sum(axis=0)
        floor += (block < edges[1]).sum(axis=0)
    return {
        "max_activation": high,
        "active_share": above / len(rows),
        "floor_share": floor / len(rows),
    }


def pole_features(acts, ids, positions, counted, threshold: float) -> dict[str, dict]:
    """Return each pole's features, as the predictor reads them from an audit's scan.

    The R² values read every counted token. The maximum and the shares leave each piece's
    first token out. An audit does that only for a pole with a first-token floor, which the
    cache can't tell. For another pole, a few hundred of 200,000 tokens change little.

    Args:
        acts: The activations, ``[rows, width]``. Indexing it with row numbers gives floats.
        ids: Per row, its token id.
        positions: Per row, its position in its piece.
        counted: Per row, True when the scan counted the token.
        threshold: The active line, as a fraction of the pole's maximum.

    Returns:
        Per pole, a list for each feature of :data:`FEATURES`, with one value per neuron.
        ``log_max_activation`` is None for a dead pole, whose maximum is 0.

    Example:
        >>> acts = np.array([[9.0], [1.0], [0.0], [0.0]])
        >>> found = pole_features(acts, np.array([1, 2, 3, 3]), np.arange(4), np.ones(4), 0.25)
        >>> found["positive"]["log_max_activation"], found["negative"]["log_max_activation"]
        ([0.0], [None])
    """
    ids, positions = np.asarray(ids), np.asarray(positions)
    rows = np.flatnonzero(counted)
    later = rows[positions[rows] > 0]
    found = {}
    for pole, sign in (("positive", 1.0), ("negative", -1.0)):
        shape = histogram_shares(acts, later, sign, threshold)
        top = shape["max_activation"].tolist()
        found[pole] = {
            "token_r2": explained_share(acts, rows, ids[rows], sign).tolist(),
            "position_r2": explained_share(acts, rows, positions[rows], sign).tolist(),
            "active_share": shape["active_share"].tolist(),
            "floor_share": shape["floor_share"].tolist(),
            "log_max_activation": [math.log(m) if m > 0 else None for m in top],
        }
    return found


def entry_features(entry, threshold: float) -> dict[str, dict]:
    """Return the entry's pole features, computed once and then read from its folder.

    Args:
        entry: A ``layer_cache.Entry``.
        threshold: The active line, as a fraction of the pole's maximum.

    Returns:
        What :func:`pole_features` returns.
    """
    from openinterpretability.planning.planner_shares import _Activations

    path = entry.path / FEATURES_FILE
    try:
        stored = json.loads(path.read_text())
        if stored["threshold"] == threshold:
            return stored["features"]
    except (OSError, ValueError, KeyError):
        pass
    read = (entry.rows(name) for name in ("ids", "positions", "counted"))
    features = pole_features(_Activations(entry), *read, threshold)
    tmp = path.with_name(f".{FEATURES_FILE}.{os.getpid()}")
    tmp.write_text(json.dumps({"threshold": threshold, "features": features}))
    tmp.replace(path)  # atomic: a parallel draw reads a whole file or none
    return features


def pole_score(ranking: dict, pole: str, values: dict[str, float]) -> float:
    """Return a pole's score: its log-odds of VERIFIED, less the terms its layer shares.

    Args:
        ranking: The weights, as ``draw-ranking.json`` holds them.
        pole: ``positive`` or ``negative``.
        values: The pole's value of each of :data:`FEATURES`.

    Returns:
        The score. Only its order inside one layer has a meaning.

    Example:
        >>> term = {"mean": 1.0, "sd": 2.0, "weight": 0.5}
        >>> ranking = {"features": dict.fromkeys(FEATURES, term), "poles": {"positive": 0.25}}
        >>> pole_score(ranking, "positive", dict.fromkeys(FEATURES, 5.0))
        5.25
    """
    terms = ranking["features"]
    return ranking["poles"][pole] + sum(
        terms[name]["weight"] * (values[name] - terms[name]["mean"]) / terms[name]["sd"]
        for name in FEATURES
    )


def ranked_rows(layer: int, features: dict[str, dict], ranking: dict, max_share: float) -> list:
    """Return the layer's poles that an audit can study, the highest score first.

    Args:
        layer: The layer.
        features: What :func:`pole_features` returns.
        ranking: The weights, as ``draw-ranking.json`` holds them.
        max_share: A pole with this active share or more is default-on, so it is left out.

    Returns:
        Dicts with ``layer``, ``neuron``, ``pole`` and ``score``.

    Example:
        >>> term = {"mean": 0.0, "sd": 1.0, "weight": 1.0}
        >>> ranking = {"features": dict.fromkeys(FEATURES, term), "poles": {"positive": 0.0}}
        >>> values = dict.fromkeys(FEATURES, [0.1, 0.2, 0.3]) | {"active_share": [0.0, 0.0, 0.5]}
        >>> rows = ranked_rows(4, {"positive": values}, ranking, max_share=0.5)
        >>> [r["neuron"] for r in rows]
        [1, 0]
    """
    rows = []
    for pole, columns in features.items():
        for neuron, log_max in enumerate(columns["log_max_activation"]):
            if log_max is None or columns["active_share"][neuron] >= max_share:
                continue
            values = {name: columns[name][neuron] for name in FEATURES}
            score = pole_score(ranking, pole, values)
            rows.append({"layer": layer, "neuron": neuron, "pole": pole, "score": score})
    return sorted(rows, key=lambda r: -r["score"])


def top_rows(model: str, rows: list[dict], taken: set[str]) -> list[dict]:
    """Return the top tenth of the free poles, and at least one when any is free.

    Args:
        model: The model's Hub name.
        rows: The rows from :func:`ranked_rows`.
        taken: The studied slugs and the claim keys of open PRs.

    Returns:
        The first rows of ``rows`` that are not taken.

    Example:
        >>> rows = [{"layer": 0, "neuron": n, "pole": "positive"} for n in range(12)]
        >>> [r["neuron"] for r in top_rows("toy/model", rows, {"toy--model/L0/N0-positive"})]
        [1, 2]
    """
    from openinterpretability.planning.planner import claim_key
    from openinterpretability.planning.planner_effects import unit_slug

    free = [r for r in rows if not {(s := unit_slug(model, r)), claim_key(s)} & taken]
    return free[: math.ceil(TOP_SHARE * len(free))]


def steered_draw(rng: random.Random, model: str, pyproject: Path, taken: set[str], window):
    """An explore Candidate from the top of one cached layer's ranking, or None.

    It takes one draw from ``rng`` for the share. If it steers, it takes one more for the
    layer and one for the pole.

    Args:
        rng: The planner's random generator.
        model: The model's Hub name.
        pyproject: The project's ``pyproject.toml``. The weights are under its folder.
        taken: The studied slugs and the claim keys of open PRs.
        window: The model's scan window in tokens, or None.

    Returns:
        An explore ``Candidate`` that names its pole, or None for a uniform draw.
    """
    from openinterpretability.core.schemas import ReviewPolicy
    from openinterpretability.harness.layer_cache import LayerCache
    from openinterpretability.planning.planner import SKILLS, Candidate, _audit_options
    from openinterpretability.planning.planner_effects import unit_slug
    from openinterpretability.planning.planner_shares import layer_entries

    path = pyproject.parent / RANKING
    if rng.random() >= steered_draws(pyproject) or not path.exists():
        return None
    cache = LayerCache.default()
    entries = layer_entries(cache, model) if cache is not None else {}
    if not entries:
        return None
    layer = rng.choice(sorted(entries))
    policy = ReviewPolicy()
    features = entry_features(entries[layer], policy.activation_threshold)
    ranking = json.loads(path.read_text())
    top = top_rows(model, ranked_rows(layer, features, ranking, policy.max_active_share), taken)
    if not top:
        return None
    # One of the top tenth at random, not the best, so that parallel agents spread out.
    row = rng.choice(top)
    audit = (
        f"open-interpretability audit --model {model} --layer {layer} "
        f"--neuron {row['neuron']} --pole {row['pole']} --selection steered"
    ) + (f" --window-tokens {window}" if window else "")
    return Candidate(
        kind="explore",
        model=model,
        weight=0.0,
        rationale=f"new pole from the top {len(top)} free poles of cached layer {layer}, as the "
        "verify predictor ranks them; selection steered, so it doesn't count towards registry "
        "statistics",
        commands=[audit],
        slug=unit_slug(model, row),
        skills=SKILLS["explore"],
        layer=layer,
        audit=_audit_options([audit]),
    )
