"""Test if sisters sit at the same relative depth in both models (#4441).

A sister is a mutual best match above the rotated reference
(`open-interpretability sisters`, `open-interpretability head-sisters`). This script takes
every sister in the stored rows and compares the relative depths of its two units. The
relative depth of a layer is ``layer / (layers - 1)``: 0 is the first layer, 1 the last.
The site's sister graph places units by the same value.

The chance level keeps each model's depths and breaks the pairing. The second model's
depths are shuffled among the pair's sisters, and the median gap is computed again. So the
test asks if the pairing aligns depths, and not if verified units cluster at some depths.

    uv run python scripts/layer_depth.py            # writes docs/analyses/layer-depth.json
    uv run python scripts/layer_depth.py --check    # fails if the file is stale
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from openinterpretability.core.identifiers import model_slug  # noqa: E402
from openinterpretability.crossmodel.head_sisters import load_rows as load_head_rows  # noqa: E402
from openinterpretability.crossmodel.sisters import load_rows as load_neuron_rows  # noqa: E402

NEURONS = ROOT / "docs" / "analyses" / "sister-neurons.jsonl"
HEADS = ROOT / "docs" / "analyses" / "sister-heads.jsonl"
OUT = ROOT / "docs" / "analyses" / "layer-depth.json"
PERMUTATIONS = 10_000
SEED = 4441
_LAYER = re.compile(r"/L(\d+)/")


@dataclass(frozen=True)
class Sister:
    """One sister pair: a unit in model ``a`` and its sister in model ``b``, by layer."""

    a: str
    b: str
    a_unit: str
    b_unit: str
    a_layer: int
    b_layer: int
    a_layers: int
    b_layers: int

    @property
    def a_depth(self) -> float:
        """The relative depth of the unit in model ``a``."""
        return depth(self.a_layer, self.a_layers)

    @property
    def b_depth(self) -> float:
        """The relative depth of the unit in model ``b``."""
        return depth(self.b_layer, self.b_layers)


def depth(layer: int, layers: int) -> float:
    """The relative depth of ``layer`` in a model of ``layers`` layers, from 0 to 1.

    Args:
        layer: The layer, from 0.
        layers: The model's number of layers.

    Returns:
        0 for the first layer and 1 for the last; 0 when the model has one layer.

    >>> depth(0, 12), depth(11, 12), depth(3, 1)
    (0.0, 1.0, 0.0)
    """
    return layer / (layers - 1) if layers > 1 else 0.0


def _model(slug: str) -> str:
    """The model part of a unit's slug.

    Args:
        slug: The unit's slug, such as ``gpt2/L3/N7-positive``.

    Returns:
        The part before the layer, such as ``gpt2``.
    """
    return slug.split("/L", 1)[0]


def sisters(neuron_rows, head_rows) -> dict[str, list[Sister]]:
    """Every sister in the rows, once each, by kind (``neuron`` or ``head``).

    A pair that both models' searches found counts once. Each pair is oriented so that
    model ``a`` is the one whose slug sorts first.

    Args:
        neuron_rows: The neuron-pole rows (``SisterRow``).
        head_rows: The head rows (``HeadSisterRow``).

    Returns:
        The sisters of each kind, sorted by model pair and unit.
    """
    out: dict[str, list[Sister]] = {}
    for kind, rows in (("neuron", neuron_rows), ("head", head_rows)):
        seen: dict[tuple[str, str], Sister] = {}
        for row in rows:
            match = row.sister
            if match is None or row.layers is None or row.other_layers is None:
                continue
            other = model_slug(row.other)
            unit = f"L{match.layer}/" + (
                f"N{match.neuron_idx}-{match.pole}" if kind == "neuron" else f"H{match.head_idx}"
            )
            here = (_model(row.slug), row.slug, int(_LAYER.search(row.slug)[1]), row.layers)
            there = (other, f"{other}/{unit}", match.layer, row.other_layers)
            first, second = sorted((here, there))
            key = (first[1], second[1])
            seen.setdefault(key, Sister(first[0], second[0], first[1], second[1],
                                        first[2], second[2], first[3], second[3]))  # fmt: skip
        out[kind] = sorted(seen.values(), key=lambda s: (s.a, s.b, s.a_unit, s.b_unit))
    return out


def _gaps(a: list[float], b: list[float]) -> list[float]:
    """The absolute gaps between paired depths.

    Args:
        a: The depths in one model.
        b: The paired depths in the other.

    Returns:
        ``|a[i] - b[i]|`` for each pair.
    """
    return [abs(x - y) for x, y in zip(a, b, strict=True)]


def ranks(values: list[float]) -> list[float]:
    """The ranks of ``values``, from 1, with tied values given their mean rank.

    Args:
        values: The values to rank.

    Returns:
        Each value's rank, in the order of ``values``.

    >>> ranks([0.5, 0.1, 0.5])
    [2.5, 1.0, 2.5]
    """
    order = sorted(range(len(values)), key=values.__getitem__)
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(a: list[float], b: list[float]) -> float | None:
    """Spearman's rank correlation, or ``None`` when either side has no spread.

    Args:
        a: One variable.
        b: The other, paired with ``a``.

    Returns:
        The correlation of the ranks, to 4 places.

    >>> spearman([0, 1, 2], [0, 2, 4]), spearman([0, 1, 2], [2, 1, 0]), spearman([1, 1], [0, 1])
    (1.0, -1.0, None)
    """
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((y - mb) ** 2 for y in rb)
    if va == 0 or vb == 0:
        return None
    return round(cov / (va * vb) ** 0.5, 4)


def permutation_test(groups, permutations: int = PERMUTATIONS, seed: int = SEED) -> dict:
    """The median gap of ``groups`` against the gap when each group's pairing is shuffled.

    Args:
        groups: For each model pair, its sisters' depths in ``a`` and in ``b``.
        permutations: The number of shuffles.
        seed: The seed of the shuffles.

    Returns:
        ``median_gap``, the chance level ``null_median_gap`` (the median over the
        shuffles of their median gap), and ``p``: the share of shuffles, with the +1
        correction, whose median gap is at most the observed one.
    """
    rng = random.Random(seed)
    observed = median(g for a, b in groups for g in _gaps(a, b))
    nulls = []
    for _ in range(permutations):
        gaps = []
        for a, b in groups:
            shuffled = list(b)
            rng.shuffle(shuffled)
            gaps += _gaps(a, shuffled)
        nulls.append(median(gaps))
    at_most = sum(n <= observed for n in nulls)
    return {"median_gap": round(observed, 4), "null_median_gap": round(median(nulls), 4),
            "p": round((at_most + 1) / (permutations + 1), 5)}  # fmt: skip


def layer_map(pairs: list[Sister]) -> list[dict]:
    """For each layer of model ``a`` with sisters, the layer of ``b`` that its sisters sit at.

    ``found`` is the layer of ``b`` nearest the median relative depth of the layer's
    sisters there. ``predicted`` is the layer of ``b`` at the layer's own relative depth.

    Args:
        pairs: The sisters of one model pair.

    Returns:
        One entry for each layer of ``a``, with its count of sisters.
    """
    by_layer: dict[int, list[Sister]] = defaultdict(list)
    for s in pairs:
        by_layer[s.a_layer].append(s)
    out = []
    for layer in sorted(by_layer):
        group = by_layer[layer]
        b_layers = group[0].b_layers
        found = round(median(s.b_depth for s in group) * (b_layers - 1))
        predicted = round(group[0].a_depth * (b_layers - 1))
        out.append({"layer": layer, "sisters": len(group), "found": found,
                    "predicted": predicted})  # fmt: skip
    return out


def analyse(found: dict[str, list[Sister]], permutations: int = PERMUTATIONS) -> dict:
    """The test for each kind of unit and model pair, and pooled over the pairs.

    ``median_signed_gap`` is the median of the depth in ``b`` less the depth in ``a``. It is
    below 0 when sisters sit shallower in ``b``. ``map_within_one_layer`` counts the layers
    of ``a`` whose found layer in ``b`` is at most one layer from the predicted one.

    Args:
        found: The sisters by kind, from :func:`sisters`.
        permutations: The number of shuffles in each test.

    Returns:
        The results by kind, as ``layer-depth.json`` stores them.
    """
    out: dict = {"permutations": permutations, "seed": SEED, "kinds": {}}
    for kind, pairs in found.items():
        by_pair: dict[tuple[str, str], list[Sister]] = defaultdict(list)
        for s in pairs:
            by_pair[(s.a, s.b)].append(s)
        rows, groups = [], []
        for (a, b), group in sorted(by_pair.items()):
            da, db = [s.a_depth for s in group], [s.b_depth for s in group]
            groups.append((da, db))
            map_ = layer_map(group)
            within = sum(abs(m["found"] - m["predicted"]) <= 1 for m in map_)
            signed = round(median(y - x for x, y in zip(da, db, strict=True)), 4)
            rows.append({"a": a, "b": b, "layers": [group[0].a_layers, group[0].b_layers],
                         "sisters": len(group), "spearman": spearman(da, db),
                         "median_signed_gap": signed,
                         **permutation_test([(da, db)], permutations),
                         "map_within_one_layer": [within, len(map_)],
                         "layer_map": map_})  # fmt: skip
        pooled = permutation_test(groups, permutations) if groups else None
        # Layer 0 holds many token detectors whose sisters are at layer 0 too. Without
        # them, the test shows if the other layers also align.
        deeper = [[s for s in g if s.a_layer and s.b_layer] for g in by_pair.values()]
        deeper_groups = [([s.a_depth for s in g], [s.b_depth for s in g]) for g in deeper if g]
        out["kinds"][kind] = {
            "sisters": len(pairs), "pooled": pooled,
            "beyond_first_layer": {"sisters": sum(len(g) for g in deeper),
                                   **permutation_test(deeper_groups, permutations)}
            if deeper_groups else None,
            "pairs": rows,
        }  # fmt: skip
    return out


def render(neurons: Path = NEURONS, heads: Path = HEADS, permutations: int = PERMUTATIONS) -> str:
    """The JSON text of the analysis of the rows in ``neurons`` and ``heads``.

    Args:
        neurons: The neuron-pole sister rows (JSONL).
        heads: The head sister rows (JSONL).
        permutations: The number of shuffles in each test.

    Returns:
        The analysis on one line, ending with a newline.
    """
    neuron_rows = [row for rows in load_neuron_rows(neurons).values() for row in rows]
    found = sisters(neuron_rows, load_head_rows(heads))
    return json.dumps(analyse(found, permutations)) + "\n"  # one line: the file is data


def main(argv: list[str] | None = None) -> int:
    """Write the analysis, or compare it with the file.

    Args:
        argv: The command-line arguments, or ``None`` for ``sys.argv``.

    Returns:
        The exit code: 1 when ``--check`` finds the file stale, else 0.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the file differs.")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    text = render()
    if args.check:
        if not args.out.exists() or args.out.read_text() != text:
            print(f"{args.out}: stale; run scripts/layer_depth.py")
            return 1
        return 0
    args.out.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
