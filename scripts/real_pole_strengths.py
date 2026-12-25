"""Fit the strength distribution of real poles, per model (#9046, step 1).

The script reads only records in the repo. It needs no model. Each experiment record
holds ``activation_histogram``: the counts of every scanned token, in 30 bins of equal
width from 0 to the pole's maximum. The script scales each pole to units of its
maximum, pools the poles of one model, and splits the pool at the protocol's
``activation_threshold``. The part at or above it is *active*. The part below it is
*background*.

It writes ``docs/analyses/real-pole-strengths.json``.

Usage:
    uv run python scripts/real_pole_strengths.py
"""

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs/analyses/real-pole-strengths.json"
THRESHOLD = 0.25  # the protocol's activation_threshold, in units of the pole's maximum
BOOTSTRAP = 1000
SEED = 9046
QUANTILES = (0.1, 0.5, 0.9)
# The synthetic units of #3565: an active token is s · jitter, the background is σ · |noise|.
SYNTHETIC = {"active": (0.5, 1.5), "background_sigma": {"clean": 0.03, "noisy": 0.12}}


BINS = 30  # every histogram has 30 equal bins from 0 to the pole's maximum
GRID = sorted({i / BINS for i in range(BINS + 1)} | {THRESHOLD})  # the bin edges and the cut


def pole_shares(histogram: dict) -> list[float] | None:
    """Return one pole's share of tokens on each cell of GRID, or None if it has no spread.

    A bin that straddles THRESHOLD is shared out by width, as if the tokens in it were
    spread evenly.

    Args:
        histogram: ``activation_histogram`` of a record: ``bin_edges`` and ``counts``.

    Returns:
        One share for each interval between two neighbours of GRID. None when the
        maximum is not positive or no token was counted.
    """
    counts, total = histogram["counts"], sum(histogram["counts"])
    if histogram["bin_edges"][-1] <= 0 or total == 0 or len(counts) != BINS:
        return None
    shares = []
    for low, high in zip(GRID, GRID[1:], strict=False):
        index = min(int(low * BINS + 1e-9), BINS - 1)
        shares.append(counts[index] / total * (high - low) * BINS)
    return shares


def quantile(weights: list[float], q: float) -> float | None:
    """Return the q-quantile of a mix that is uniform on each cell of GRID.

    Args:
        weights: The mass on each interval between two neighbours of GRID.
        q: A fraction in [0, 1].
    """
    total, seen = sum(weights), 0.0
    if total <= 0:
        return None
    for (low, high), weight in zip(zip(GRID, GRID[1:], strict=False), weights, strict=True):
        if weight > 0 and seen + weight >= q * total:
            return low + (high - low) * (q * total - seen) / weight
        seen += weight
    return GRID[-1]


def summarise(poles: list[list[float]]) -> dict:
    """Pool poles of one model: each pole counts once, whatever its token count.

    Args:
        poles: The output of ``pole_shares`` for each pole.

    Returns:
        The active share of tokens, the quantiles of both parts and the share of
        background tokens above 0.1.
    """
    pooled = [sum(column) / len(poles) for column in zip(*poles, strict=True)]
    cut = GRID.index(THRESHOLD)
    background, active = pooled[:cut], [0.0] * cut + pooled[cut:]
    background += [0.0] * (len(pooled) - cut)
    above = sum(
        w * (hi - max(lo, 0.1)) / (hi - lo)
        for (lo, hi), w in zip(zip(GRID, GRID[1:], strict=False), background, strict=True)
        if hi > 0.1 and w
    )
    return {
        "active_share": sum(active) / sum(pooled),
        "active": {f"q{int(q * 100)}": quantile(active, q) for q in QUANTILES},
        "background": {f"q{int(q * 100)}": quantile(background, q) for q in QUANTILES},
        "background_above_0.1": above / sum(background),
    }


def split(shares: list[float]) -> tuple[list[float], list[float]]:
    """Return the background and the active mass on each cell of GRID.

    Args:
        shares: The output of ``pole_shares`` for one pole.

    Returns:
        The mass below THRESHOLD (zero above it), and the mass at or above it (zero below).
    """
    cut = GRID.index(THRESHOLD)
    return shares[:cut] + [0.0] * (len(shares) - cut), [0.0] * cut + shares[cut:]


def interval(poles: list[list[float]], rng: random.Random) -> list[float]:
    """Return a 95% bootstrap interval, over poles, of the median active strength.

    Args:
        poles: The output of ``pole_shares`` for each pole.
        rng: The random generator.
    """
    medians = sorted(
        summarise(rng.choices(poles, k=len(poles)))["active"]["q50"] for _ in range(BOOTSTRAP)
    )
    return [medians[int(0.025 * BOOTSTRAP)], medians[int(0.975 * BOOTSTRAP) - 1]]


def load(root: Path) -> dict[str, list[list[float]]]:
    """Read every experiment record's histogram, by model folder.

    Args:
        root: The repo root.

    Returns:
        The model folder's name and the shares of its poles with a histogram.
    """
    by_model = defaultdict(list)
    for path in sorted((root / "wiki/experiments").glob("*/**/*.json")):
        submission = json.loads(path.read_text()).get("submission", {})
        histogram = submission.get("activation_histogram")
        if submission.get("first_token_floor") or not histogram:
            continue
        shares = pole_shares(histogram)
        if shares is not None:
            by_model[path.relative_to(root / "wiki/experiments").parts[0]].append(shares)
    return by_model


def model_poles(root: Path, model: str) -> dict[str, list[float]]:
    """Read the shares of every pole of one model that has an active and a background part.

    Args:
        root: The repo root.
        model: The model's folder in ``wiki/experiments``.

    Returns:
        The record's path, relative to ``wiki/experiments``, and its shares.
    """
    out = {}
    for path in sorted((root / "wiki/experiments" / model).glob("**/*.json")):
        submission = json.loads(path.read_text()).get("submission", {})
        histogram = submission.get("activation_histogram")
        if submission.get("first_token_floor") or not histogram:
            continue
        shares = pole_shares(histogram)
        if shares is not None and all(sum(part) > 0 for part in split(shares)):
            out[str(path.relative_to(root / "wiki/experiments"))] = shares
    return out


def main() -> None:
    """Write the per-model summary."""
    rng = random.Random(SEED)
    result = {"threshold": THRESHOLD, "synthetic": SYNTHETIC, "models": {}}
    for model, poles in sorted(load(ROOT).items()):
        row = summarise(poles)
        row["poles"] = len(poles)
        row["active_median_95ci"] = interval(poles, rng)
        result["models"][model] = row
    OUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
