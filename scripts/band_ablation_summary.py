"""The summary of a band-ablation run (#7327): shares below the line, with intervals.

``scripts/band_ablation.py summary`` prints these rows. A row of the run holds one pole's
band effects (``band_ablation.pole_row``).
"""

from __future__ import annotations

import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from band_ablation import BANDS, BELOW, BOOTSTRAP, SEED  # noqa: E402


def share_below(rows: list[dict], key: str = "kl") -> float | None:
    """The share of the summed band effects that lies below the line, over ``rows``.

    It is a ratio of sums over poles, so a pole with a large effect weighs more.

    Args:
        rows: Pole rows, each with a list of ``len(BANDS)`` band effects under ``key``.
        key: ``"kl"`` or ``"dloss"`` (or the ``_record`` variants).

    Examples:
        >>> share_below([{"kl": [1.0, 1.0, 1.0, 1.0]}, {"kl": [0.0, 0.0, 2.0, 4.0]}])
        0.2
        >>> share_below([{"kl": [0.0, 0.0, 0.0, 0.0]}]) is None
        True
    """
    below = sum(sum(r[key][:BELOW]) for r in rows)
    total = sum(sum(r[key]) for r in rows)
    return below / total if total > 0 else None


def bootstrap(rows: list[dict], key: str = "kl", draws: int = BOOTSTRAP, seed: int = SEED):
    """A 95% bootstrap interval of :func:`share_below`, resampling poles.

    Args:
        rows: Pole rows.
        key: The effect to share.
        draws: The number of resamples.
        seed: The resamples' seed.

    Returns:
        ``(low, high)``, or None when no resample has a positive total.

    Examples:
        >>> bootstrap([{"kl": [1.0, 0.0, 1.0, 0.0]}] * 3, draws=50)
        (0.5, 0.5)
    """
    rng = random.Random(seed)
    values = []
    for _ in range(draws):
        value = share_below([rng.choice(rows) for _ in rows], key)
        if value is not None:
            values.append(value)
    if not values:
        return None
    values.sort()
    return values[int(0.025 * len(values))], values[min(len(values) - 1, int(0.975 * len(values)))]


def pole_shares(rows: list[dict], key: str = "kl") -> list[float]:
    """Each pole's own share of its band effects below the line, for poles with an effect.

    Args:
        rows: Pole rows.
        key: The effect to share.

    Examples:
        >>> pole_shares([{"kl": [1.0, 1.0, 0.0, 2.0]}, {"kl": [0.0, 0.0, 0.0, 0.0]}])
        [0.5]
    """
    return [sum(r[key][:BELOW]) / sum(r[key]) for r in rows if sum(r[key]) > 0]


def median_ci(values: list[float], draws: int = BOOTSTRAP, seed: int = SEED):
    """The median of ``values`` and a 95% bootstrap interval of it, or Nones when empty.

    Args:
        values: The values.
        draws: The number of resamples.
        seed: The resamples' seed.

    Examples:
        >>> median_ci([0.2, 0.2, 0.2], draws=20)
        (0.2, (0.2, 0.2))
        >>> median_ci([])
        (None, None)
    """
    if not values:
        return None, None
    rng = random.Random(seed)
    meds = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(draws))
    return statistics.median(values), (meds[int(0.025 * draws)], meds[int(0.975 * draws) - 1])


EFFECTS = ("kl", "dloss", "kl_zero", "dloss_zero")  # the band effects of each row


def views(row: dict) -> list[tuple[str, dict]]:
    """The sets that one pole row counts in, each with the band effects it counts.

    A VERIFIED row counts also in ``"verified, record max"``, with the effects under the
    record's max. When that max is within ``RECORD_TOLERANCE`` of the measured one, the row
    has no ``record`` entry and its own effects stand.

    Args:
        row: One pole row of the run.

    Examples:
        >>> r = {"set": "verified", "kl": [1], "dloss": [1], "kl_zero": [1], "dloss_zero": [1],
        ...      "kl_full": 1.0, "tokens": [1], "record": {"kl": [2], "dloss": [2],
        ...      "kl_zero": [2], "dloss_zero": [2], "tokens": [3]}}
        >>> [(name, v["kl"], v["tokens"], v["kl_full"]) for name, v in views(r)]
        [('verified', [1], [1], 1.0), ('verified, record max', [2], [3], 1.0)]
        >>> [name for name, _ in views(r | {"set": "random"})]
        ['random']
    """
    keys = (*EFFECTS, "tokens")
    own = {k: row[k] for k in keys} | {"kl_full": row["kl_full"]}
    out = [(row["set"], own)]
    if row["set"] == "verified":
        alt = row.get("record")
        out.append(("verified, record max", own if alt is None else
                    {k: alt[k] for k in keys} | {"kl_full": row["kl_full"]}))  # fmt: skip
    return out


def summarise(rows: list[dict]) -> list[dict]:
    """One summary row per set (VERIFIED, random, VERIFIED with the record's max) and layer.

    Args:
        rows: The script's pole rows.

    Returns:
        Rows with ``set``, ``layer`` (``"all"`` or a layer) and ``poles``. For each effect of
        ``EFFECTS``, the share below the line over the summed effects, and its interval. For
        each KL, the median of the poles' own shares, and its interval. Also the mean band KLs
        of each ablation, the mean whole-pole KL, and each band's share of the fit tokens.

    Examples:
        >>> r = {"set": "random", "layer": 0, "kl": [1.0, 1.0, 1.0, 1.0],
        ...      "dloss": [0.0, 1.0, 0.0, 1.0], "kl_zero": [0.0, 1.0, 1.0, 2.0],
        ...      "dloss_zero": [0.0, 0.0, 1.0, 1.0], "kl_full": 3.0, "tokens": [6, 2, 1, 1]}
        >>> out = summarise([r])
        >>> [(s["layer"], s["kl_share"], s["kl_zero_share"], s["dloss_zero_share"]) for s in out]
        [(0, 0.5, 0.25, 0.0), ('all', 0.5, 0.25, 0.0)]
        >>> out[0]["token_share"], out[0]["kl_zero_total_mean"]
        ([0.6, 0.2, 0.1, 0.1], 4.0)
    """
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        for name, view in views(row):
            for layer in ("all", row["layer"]):
                groups.setdefault((name, layer), []).append(view)
    out = []
    for (name, layer), group in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        tokens = [sum(g["tokens"][b] for g in group) for b in range(len(BANDS))]
        summary = {"set": name, "layer": layer, "poles": len(group)}
        for key in EFFECTS:
            summary |= {f"{key}_share": share_below(group, key), f"{key}_ci": bootstrap(group, key)}
        for key in ("kl", "kl_zero"):
            med, ci = median_ci(pole_shares(group, key))
            summary |= {f"{key}_pole_median": med, f"{key}_pole_median_ci": ci}
            summary[f"{key}_band_mean"] = [sum(g[key][b] for g in group) / len(group)
                                           for b in range(len(BANDS))]  # fmt: skip
            summary[f"{key}_total_mean"] = sum(summary[f"{key}_band_mean"])
        summary["kl_full_mean"] = sum(g["kl_full"] for g in group) / len(group)
        summary["token_share"] = [t / sum(tokens) for t in tokens]
        out.append(summary)
    return out
