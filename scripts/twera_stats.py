"""The rankings and statistics of the TWERA wiring analysis of issue 8852.

They are pure functions on maps from a neuron to a score, with no model. The module
``twera_wiring`` says what each score means.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence

import numpy as np

K = 10  # the top connections that a wiring reading keeps
SEED = 8852
SHUFFLES = 20  # the shuffles of the null, for each unit and direction
BOOTSTRAP = 2000  # the resamples of each interval
DIRECTIONS = ("upstream", "downstream")
MEASURES = ("overlap", "spearman", "spearman_all")

Key = tuple[int, int]  # (layer, neuron)

# -- the rankings -----------------------------------------------------------------------------


def top_keys(scores: dict[Key, float], k: int = K) -> list[Key]:
    """The ``k`` keys of largest ``|score|``, largest first, ties in key order.

    Args:
        scores: A score for each neuron.
        k: How many keys to keep.

    Examples:
        >>> top_keys({(0, 1): -3.0, (0, 2): 1.0, (1, 0): 2.0}, k=2)
        [(0, 1), (1, 0)]
    """
    return sorted(scores, key=lambda key: (-abs(scores[key]), key))[:k]


def overlap(a: Sequence[Key], b: Sequence[Key]) -> float:
    """The share of ``b``'s keys that ``a`` also has.

    Args:
        a: One top list.
        b: The reference top list.

    Examples:
        >>> overlap([(0, 1), (0, 2)], [(0, 2), (0, 3)])
        0.5
        >>> overlap([(0, 1)], [])
        nan
    """
    if not b:
        return float("nan")
    return len(set(a) & set(b)) / len(b)


def _ranks(values: np.ndarray) -> np.ndarray:
    """Ranks from 1, with ties given their mean rank.

    Args:
        values: The values to rank.

    Examples:
        >>> _ranks(np.array([3.0, 1.0, 3.0])).tolist()
        [2.5, 1.0, 2.5]
    """
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    last = np.cumsum(counts)  # the rank of each distinct value's last copy
    return ((last - counts + 1 + last) / 2)[inverse]


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman's correlation; ``nan`` when either side is constant or has under 3 values.

    Args:
        x: The first values.
        y: The second values, paired with ``x``.

    Examples:
        >>> round(spearman([1, 2, 3, 4], [10, 20, 30, 25]), 6)
        0.8
        >>> spearman([1, 1, 1], [1, 2, 3])
        nan
    """
    a, b = np.asarray(x, float), np.asarray(y, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(_ranks(a), _ranks(b))[0, 1])


def agreement(method: dict[Key, float], activations: dict[Key, float], k: int = K) -> dict:
    """How the top ``k`` of ``method`` agrees with the top ``k`` of ``activations``.

    ``spearman`` is over the union of the two top lists, on ``|score|``. When the lists
    share few neurons, it is negative by construction: each list's neurons are low in the
    other. So ``spearman_all`` is over every neuron that ``method`` scores. A neuron that
    the activations reading doesn't list has an activations score of 0.

    Args:
        method: A score for each neuron, from raw weights, TWERA or the null.
        activations: Each neuron's activations reading.
        k: The length of each top list.

    Examples:
        >>> m = {(0, 0): 4.0, (0, 1): 3.0, (0, 2): 0.1}
        >>> a = {(0, 0): 2.0, (0, 1): -1.0, (0, 2): 1.5}
        >>> agreement(m, a, k=2)
        {'overlap': 0.5, 'spearman': 0.5, 'spearman_all': 0.5}
    """
    mine, theirs = top_keys(method, k), top_keys(activations, k)
    union = sorted(set(mine) | set(theirs))
    return {
        "overlap": overlap(mine, theirs),
        "spearman": spearman(
            [abs(method.get(key, 0.0)) for key in union],
            [abs(activations.get(key, 0.0)) for key in union],
        ),
        "spearman_all": spearman(
            [abs(v) for v in method.values()],
            [abs(activations.get(key, 0.0)) for key in method],
        ),
    }


def twera_upstream(raw: dict[Key, float], factor: dict[Key, float]) -> dict[Key, float]:
    """Upstream TWERA: each raw weight times ``E[a_unit · a_i] / E[a_unit]``.

    Args:
        raw: Each upstream neuron's virtual weight into the unit.
        factor: Each upstream neuron's co-activation factor.

    Examples:
        >>> twera_upstream({(0, 1): 2.0, (0, 2): -1.0}, {(0, 1): 0.5, (0, 2): -3.0})
        {(0, 1): 1.0, (0, 2): 3.0}
    """
    return {key: weight * factor[key] for key, weight in raw.items()}


def twera_downstream(
    raw: dict[Key, float], positive: dict[Key, float], negative: dict[Key, float]
) -> dict[Key, float]:
    """Downstream TWERA: each later neuron's pole of larger ``|TWERA|``.

    For the positive pole, the weight is ``V`` and the factor is
    ``E[a_j^+ · a_unit] / E[a_j^+]``. For the negative pole, the weight is ``-V``.

    Args:
        raw: Each downstream neuron's virtual weight from the unit.
        positive: The co-activation factor of each neuron's positive pole.
        negative: The co-activation factor of each neuron's negative pole.

    Examples:
        >>> twera_downstream({(1, 0): 2.0}, {(1, 0): 0.5}, {(1, 0): 0.25})
        {(1, 0): 1.0}
        >>> twera_downstream({(1, 0): 2.0}, {(1, 0): 0.5}, {(1, 0): 1.0})
        {(1, 0): -2.0}
    """
    out = {}
    for key, weight in raw.items():
        up, down = weight * positive[key], -weight * negative[key]
        out[key] = up if abs(up) >= abs(down) else down
    return out


def shuffled(raw: dict[Key, float], factors: dict[Key, float], rng: random.Random) -> dict:
    """The null: ``raw`` times the co-activation factors, shuffled across the neurons.

    Args:
        raw: Each neuron's virtual weight.
        factors: Each neuron's co-activation factor (its TWERA divided by its weight).
        rng: The shuffle's random source.

    Examples:
        >>> sorted(shuffled({(0, 0): 1.0, (0, 1): 2.0}, {(0, 0): 3.0, (0, 1): 3.0},
        ...                 random.Random(0)).values())
        [3.0, 6.0]
    """
    keys = list(raw)
    values = [factors[key] for key in keys]
    rng.shuffle(values)
    return {key: raw[key] * value for key, value in zip(keys, values, strict=True)}


def factors_of(raw: dict[Key, float], twera: dict[Key, float]) -> dict[Key, float]:
    """Each neuron's co-activation factor, ``TWERA / V``, or 0 where ``V`` is 0.

    Args:
        raw: Each neuron's virtual weight.
        twera: Each neuron's TWERA.

    Examples:
        >>> factors_of({(0, 0): 2.0, (0, 1): 0.0}, {(0, 0): -1.0, (0, 1): 0.0})
        {(0, 0): -0.5, (0, 1): 0.0}
    """
    return {key: (twera[key] / w if w else 0.0) for key, w in raw.items()}


def compare(
    raw: dict[Key, float],
    twera: dict[Key, float],
    activations: dict[Key, float],
    *,
    seed: int,
    shuffles: int = SHUFFLES,
) -> dict:
    """The agreement of raw weights, TWERA and the null with the activations reading.

    Args:
        raw: Each neuron's virtual weight.
        twera: Each neuron's TWERA.
        activations: Each neuron's activations reading.
        seed: The null's seed.
        shuffles: How many shuffles the null averages.

    Examples:
        >>> raw = {(0, i): float(10 - i) for i in range(4)}
        >>> act = {(0, 3): 5.0, (0, 2): 4.0}
        >>> twera = {(0, 0): 0.0, (0, 1): 0.0, (0, 2): 1.0, (0, 3): 2.0}
        >>> out = compare(raw, twera, act, seed=0, shuffles=2)
        >>> out["raw"]["overlap"], out["twera"]["overlap"]
        (1.0, 1.0)
    """
    factors = factors_of(raw, twera)
    rng = random.Random(seed)
    nulls = [agreement(shuffled(raw, factors, rng), activations) for _ in range(shuffles)]
    return {
        "raw": agreement(raw, activations),
        "twera": agreement(twera, activations),
        "null": {
            name: float(np.nanmean([n[name] for n in nulls]))
            if any(not np.isnan(n[name]) for n in nulls)
            else float("nan")
            for name in MEASURES
        },
    }


def bootstrap(values: Iterable[float], *, seed: int = SEED, n: int = BOOTSTRAP) -> dict:
    """The mean of ``values`` with a 95% percentile bootstrap interval; ``nan`` is left out.

    Args:
        values: One value for each unit.
        seed: The resampling seed.
        n: How many resamples.

    Examples:
        >>> bootstrap([1.0, 1.0, float("nan")])
        {'mean': 1.0, 'low': 1.0, 'high': 1.0, 'n': 2}
        >>> bootstrap([])["n"]
        0
    """
    x = np.array([v for v in values if not np.isnan(v)], float)
    if not len(x):
        return {"mean": float("nan"), "low": float("nan"), "high": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return {
        "mean": round(float(x.mean()), 4),
        "low": round(float(np.percentile(means, 2.5)), 4),
        "high": round(float(np.percentile(means, 97.5)), 4),
        "n": len(x),
    }


def summarise(rows: Sequence[dict]) -> dict:
    """Means with intervals for each model and for all, by direction and measure.

    Each paired difference is taken unit by unit: TWERA − raw and TWERA − null.

    Args:
        rows: The per-unit rows that :func:`unit_row` writes.

    Examples:
        >>> agree = {"overlap": 0.5, "spearman": 0.5, "spearman_all": 0.5}
        >>> row = {"model": "m", "upstream": {"raw": agree, "twera": agree, "null": agree},
        ...        "downstream": {"raw": agree, "twera": agree, "null": agree}}
        >>> summarise([row])["all"]["upstream"]["overlap"]["twera_minus_raw"]["mean"]
        0.0
    """
    groups = {"all": list(rows)}
    # One group for each model as well, so a model that goes the other way shows.
    for row in rows:
        groups.setdefault(row["model"], []).append(row)
    out = {}
    for name, group in groups.items():
        out[name] = {"units": len(group)}
        for direction in DIRECTIONS:
            parts = [r[direction] for r in group if r.get(direction)]
            out[name][direction] = {}
            for measure in MEASURES:
                values = {m: [p[m][measure] for p in parts] for m in ("raw", "twera", "null")}
                out[name][direction][measure] = {
                    **{m: bootstrap(v) for m, v in values.items()},
                    "twera_minus_raw": bootstrap(
                        [t - r for t, r in zip(values["twera"], values["raw"], strict=True)]
                    ),
                    "twera_minus_null": bootstrap(
                        [t - r for t, r in zip(values["twera"], values["null"], strict=True)]
                    ),
                }
    return out
