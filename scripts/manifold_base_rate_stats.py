"""Summarise the base rate of the multi-dimensional feature check (#8531).

The rows come from ``scripts/manifold_base_rate.py``, one per unit. Each row holds every
family's p-value, its frequency-matched p-value, and its control-set passes. The tests share
partners inside a layer, so each interval resamples whole layers of a model.

    uv run python scripts/manifold_base_rate_stats.py            # writes the summary
    uv run python scripts/manifold_base_rate_stats.py --check    # fails if it is stale
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from openinterpretability.core.analysis.manifold import SIGNIFICANT  # noqa: E402
from openinterpretability.harness.scoring.manifold import FAMILIES  # noqa: E402
from scripts.manifold_base_rate import OUT as ROWS  # noqa: E402
from scripts.manifold_base_rate import SEED, SETS  # noqa: E402

OUT = ROWS.with_suffix(".json")
DRAWS = 2000
REPLAYED = 0.01  # a stored p-value this close to the new one counts as replayed


def layer_of(row: dict) -> tuple:
    """Give the block that an interval resamples: one layer of one set of weights.

    Args:
        row: A result row.

    Returns:
        The model, the seed of fresh weights and the layer.

    >>> layer_of({"model": "m", "seed": None, "unit": "L3/N5-positive"})
    ('m', None, 'L3')
    """
    return row["model"], row["seed"], row["unit"].split("/")[0]


def rate(rows: Sequence[dict], value: Callable[[dict], float]) -> list[float] | None:
    """Give the mean of ``value`` with a 95% bootstrap interval over layers.

    Args:
        rows: The result rows.
        value: Gives one row's value.

    Returns:
        The mean, the lower end and the upper end, or None with no rows.

    >>> rows = [{"model": "m", "seed": None, "unit": "L0/N1-positive"}]
    >>> rate(rows, lambda r: 1.0)
    [1.0, 1.0, 1.0]
    """
    if not rows:
        return None
    blocks: dict = defaultdict(lambda: [0.0, 0])
    for row in rows:
        block = blocks[layer_of(row)]
        block[0] += value(row)
        block[1] += 1
    parts = list(blocks.values())
    rng = random.Random(SEED)
    means = []
    for _ in range(DRAWS):
        drawn = rng.choices(parts, k=len(parts))
        means.append(sum(t for t, _ in drawn) / sum(n for _, n in drawn))
    means.sort()
    middle = sum(t for t, _ in parts) / sum(n for _, n in parts)
    ends = (means[round(0.025 * DRAWS)], means[round(0.975 * DRAWS) - 1])
    return [round(v, 4) for v in (middle, *ends)]


def family_summary(rows: Sequence[dict], family: str) -> dict:
    """Summarise one family over some units.

    Args:
        rows: The result rows.
        family: The family.

    Returns:
        The rates of p < 0.05 of the family and of its control sets, and the shown counts.
    """
    found = [r["families"][family] for r in rows]
    shown = [f for f in found if f["shown"]]

    def passes(key: str) -> list[float] | None:
        """Give the rate of one p-value below the cut.

        Args:
            key: The p-value's field.
        """
        return rate(rows, lambda r: r["families"][family][key] < SIGNIFICANT)

    # Control sets are averaged per pole so layer-level resampling weights each unit once.
    return {
        "tests": len(rows),
        "p": passes("p"),
        "control_p": rate(rows, lambda r: r["families"][family]["control_passes"] / SETS),
        "matched_p": passes("matched_p"),
        "residual_p": passes("residual_p"),
        "noise_tests": sum(f["noise"] for f in found),
        "noise_passes": sum(f["noise"] and f["p"] < SIGNIFICANT for f in found),
        "shown": len(shown),
        "control_shown": round(sum(f["control_shown"] for f in found) / SETS, 1),
        "shown_matched": sum(f["matched_p"] < SIGNIFICANT for f in shown),
        "shown_residual": sum(f["residual_p"] < SIGNIFICANT for f in shown),
    }


def arc_summary(rows: Sequence[dict], family: str) -> dict:
    """Compare a cyclic family with as many number words, both scored as a circle.

    Args:
        rows: The result rows.
        family: ``weekdays`` or ``months``.

    Returns:
        Both rates of p < 0.05, both median scores of the passes, and the share of the
        family's passes that score above 95% of the number words' passes.
    """
    real = [
        r["families"][family]["score"] for r in rows if r["families"][family]["p"] < SIGNIFICANT
    ]
    arcs = sorted(r["arc"][family][0] for r in rows if r["arc"][family][1] < SIGNIFICANT)
    cut = arcs[int(0.95 * (len(arcs) - 1))] if arcs else None
    above = sum(s > cut for s in real) if cut is not None else 0
    return {
        "p": rate(rows, lambda r: r["families"][family]["p"] < SIGNIFICANT),
        "numbers_p": rate(rows, lambda r: r["arc"][family][1] < SIGNIFICANT),
        "passes": len(real), "median_score": round(statistics.median(real), 4) if real else None,
        "numbers_median_score": round(statistics.median(arcs), 4) if arcs else None,
        "numbers_95th": cut, "passes_above": above,
    }  # fmt: skip


def replayed(rows: Iterable[dict]) -> dict:
    """Count the stored tests whose p-value came out the same here.

    Args:
        rows: The result rows.

    Returns:
        The number of stored tests, of close p-values and of equal calls at 0.05.
    """
    pairs = [(r["stored"][f][1], x["p"]) for r in rows if r["stored"]
             for f, x in r["families"].items() if f in r["stored"]]  # fmt: skip
    return {
        "tests": len(pairs),
        "close": sum(abs(a - b) <= REPLAYED for a, b in pairs),
        "same_call": sum((a < SIGNIFICANT) == (b < SIGNIFICANT) for a, b in pairs),
    }


def summarise(rows: Sequence[dict]) -> dict:
    """Build the whole summary.

    Args:
        rows: The result rows of every model.

    Returns:
        The summary, by set of poles and by model.
    """
    out: dict = {"control_sets": SETS, "sets": {}, "registry_by_model": {}}
    for group in ("registry", "random", "untrained"):
        mine = [r for r in rows if r["set"] == group]
        out["sets"][group] = {f: family_summary(mine, f) for f in FAMILIES}
    registry = [r for r in rows if r["set"] == "registry"]
    for model in sorted({r["model"] for r in registry}):
        mine = [r for r in registry if r["model"] == model]
        out["registry_by_model"][model] = {f: family_summary(mine, f) for f in FAMILIES}
    out["arc"] = {f: arc_summary(registry, f) for f in ("weekdays", "months")}
    out["replayed"] = replayed(registry)
    return out


def main() -> None:
    """Write the summary, or check that it is fresh."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = [json.loads(line) for line in ROWS.read_text(encoding="utf-8").splitlines()]
    raw = json.dumps(summarise(rows), indent=1) + "\n"
    text = re.sub(
        r"\[\n\s+([^\[\]{}]+?)\n\s+\]",
        lambda m: "[" + " ".join(m.group(1).split()) + "]",
        raw,
    )
    if args.check:
        if OUT.read_text(encoding="utf-8") != text:
            sys.exit(f"{OUT} is stale: run scripts/manifold_base_rate_stats.py")
        return
    OUT.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
