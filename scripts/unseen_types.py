"""How many neuron kinds has the random arm not seen yet? Species richness on random draws (#3542).

Each random-arm pole is one sample, at its first draw, and its kind is a species. The kind
is the code of the pole's first explanation, at the coarse or the fine level. The codes are
in ``docs/codebook/codes-v0.1.jsonl``. A draw that the scan stopped is a kind of its own: default-on
or dead. The VERIFIED poles are counted apart, each at the code of its VERIFIED explanation.

For each sample, this script gives three things. One is the accumulation curve: the kinds
seen against the draws, averaged over random orders. The second is the bias-corrected Chao1
estimate of the number of kinds, with a log-normal 95% interval. The third is the sample
coverage, 1 - f1/n.

Run:

    uv run python scripts/unseen_types.py --out papers/unseen-neuron-types/results.json
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ORDERS = 200  # random orders averaged for each accumulation curve
SEED = 3542
BANDS = ("early", "middle", "late")


def chao1(counts: Counter) -> dict:
    """The bias-corrected Chao1 estimate of the number of kinds, with a log-normal 95% interval.

    Args:
        counts: How many samples each observed kind has.

    Returns:
        ``observed``, ``f1``, ``f2``, ``estimate``, ``low`` and ``high``. With no singleton,
        the estimate is the observed count and the interval is that count.

    Examples:
        >>> round(chao1(Counter({"a": 5, "b": 2, "c": 1, "d": 1}))["estimate"], 3)  # 4 + 8/9 * 2/4
        4.444
        >>> chao1(Counter({"a": 5, "b": 3}))["high"]
        2.0
    """
    observed = len(counts)
    f1 = sum(1 for n in counts.values() if n == 1)
    f2 = sum(1 for n in counts.values() if n == 2)
    n = sum(counts.values())
    extra = (n - 1) / n * f1 * (f1 - 1) / (2 * (f2 + 1)) if n else 0.0
    estimate = observed + extra
    out = {"observed": observed, "f1": f1, "f2": f2, "estimate": estimate}
    if extra <= 0:
        return out | {"low": float(observed), "high": float(observed)}
    # The variance of the bias-corrected form, and the log-normal interval on the unseen part.
    ratio = (n - 1) / n
    var = (
        ratio * f1 * (f1 - 1) / (2 * (f2 + 1))
        + ratio**2 * f1 * (2 * f1 - 1) ** 2 / (4 * (f2 + 1) ** 2)
        + ratio**2 * f1**2 * f2 * (f1 - 1) ** 2 / (4 * (f2 + 1) ** 4)
    )
    k = math.exp(1.96 * math.sqrt(math.log(1 + var / extra**2)))
    return out | {"low": observed + extra / k, "high": observed + extra * k}


def coverage(counts: Counter) -> float:
    """The estimated sample coverage, 1 - f1/n: the chance that the next draw is a seen kind.

    Args:
        counts: How many samples each observed kind has.

    Returns:
        The coverage, or 0 for an empty sample.

    Examples:
        >>> coverage(Counter({"a": 3, "b": 1}))
        0.75
    """
    n = sum(counts.values())
    return 1 - sum(1 for c in counts.values() if c == 1) / n if n else 0.0


def accumulation(kinds: list[str], points: int = 40, seed: int = SEED) -> list[list[float]]:
    """The mean number of kinds seen after each number of draws, over :data:`ORDERS` orders.

    Args:
        kinds: Each draw's kind.
        points: How many draw counts to report, spread evenly.
        seed: The shuffles' seed.

    Returns:
        ``[draws, mean kinds seen]`` pairs, ending at all the draws.

    Examples:
        >>> accumulation(["a", "a", "b"], points=3)[-1]
        [3, 2.0]
    """
    n = len(kinds)
    at = sorted({max(1, round(n * (i + 1) / points)) for i in range(points)})
    total = Counter()
    rng = random.Random(seed)
    for _ in range(ORDERS):
        order = kinds[:]
        rng.shuffle(order)
        seen: set[str] = set()
        marks = iter(at)
        mark = next(marks)
        for i, kind in enumerate(order, 1):
            seen.add(kind)
            if i == mark:
                total[i] += len(seen)
                mark = next(marks, None)
                if mark is None:
                    break
    return [[i, total[i] / ORDERS] for i in at]


def summary(kinds: list[str]) -> dict:
    """Chao1, coverage and the accumulation curve of one sample.

    Args:
        kinds: Each draw's kind.

    Returns:
        ``draws``, ``chao1``, ``coverage``, ``counts`` and ``curve``.

    Examples:
        >>> summary(["a", "a", "b"])["coverage"]
        0.6666666666666667
    """
    counts = Counter(kinds)
    return {"draws": len(kinds), "chao1": chao1(counts), "coverage": coverage(counts),
            "counts": dict(counts.most_common()), "curve": accumulation(kinds)}  # fmt: skip


def band(layer: int, num_layers: int | None) -> str | None:
    """The third of the model's layers that ``layer`` is in, or None if the depth is unknown.

    Args:
        layer: The layer, from 0.
        num_layers: The model's layer count.

    Returns:
        ``early``, ``middle``, ``late`` or None.

    Examples:
        >>> band(5, 6), band(0, None)
        ('late', None)
    """
    if not num_layers:
        return None
    return BANDS[min(2, layer * 3 // num_layers)]


def draw_rows(items: dict) -> list[dict]:
    """Each draw's model, layer third and kind.

    Args:
        items: The draws, by pole: (time, identifier, kind).

    Returns:
        One dict per draw.
    """
    from openinterpretability.planning.planner_models import model_dims

    out = []
    for _, ident, kind in items.values():
        dims = model_dims(ident["model_name"], download=False)
        out.append({"model": ident["model_name"], "kind": kind,
                    "band": band(ident["layer"], dims[0] if dims else None)})  # fmt: skip
    return out


def samples(wiki: Path, codes: dict[str, dict], level: str) -> dict[str, list[dict]]:
    """The random arm's draws, one per pole, with each draw's kind at ``level``.

    Args:
        wiki: The registry.
        codes: The codebook dataset, by record ID.
        level: ``coarse`` or ``fine``.

    Returns:
        ``{"all": [...], "verified": [...]}``, each draw with its ``model``, ``band`` and
        ``kind``. A stopped draw's kind is ``unauditable.<outcome>``.
    """
    first: dict[str, tuple] = {}
    verified: dict[str, tuple] = {}
    for path in sorted((wiki / "experiments").rglob("*.json")):
        record = json.loads(path.read_text())
        prov = record["submission"].get("provenance") or {}
        rid = path.relative_to(wiki / "experiments").as_posix()
        if prov.get("selection") != "random" or rid not in codes:
            continue
        ident, ts = record["submission"]["identifier"], record["verdict"]["timestamp"]
        slug = rid.rsplit("/", 1)[0]
        item = (ts, ident, codes[rid][level])
        if slug not in first or ts < first[slug][0]:
            first[slug] = item
        if record["verdict"]["status"] == "VERIFIED" and slug not in verified:
            verified[slug] = item
    for path in sorted((wiki / "draws").rglob("*.json")):  # draws that the scan stopped
        draw = json.loads(path.read_text())
        if (draw.get("provenance") or {}).get("selection") != "random":
            continue
        slug = "stopped:" + path.relative_to(wiki / "draws").parent.as_posix()
        first.setdefault(slug, (draw.get("timestamp", ""), draw["identifier"],
                                f"unauditable.{draw['outcome']}"))  # fmt: skip

    return {"all": draw_rows(first), "verified": draw_rows(verified)}


@click.command()
@click.option("--wiki", "wiki_dir", default=Path("wiki"), type=click.Path(path_type=Path))
@click.option(
    "--codes", default=Path("docs/codebook/codes-v0.1.jsonl"), type=click.Path(path_type=Path)
)
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def main(wiki_dir: Path, codes: Path, out: Path) -> None:
    """Write each sample's richness estimates and accumulation curves.

    Args:
        wiki_dir: The registry.
        codes: The codebook dataset.
        out: The JSON to write.
    """
    coded = {
        json.loads(line)["id"]: json.loads(line)
        for line in codes.read_text().splitlines()
        if line.strip()
    }
    result: dict = {"codebook": "0.1", "orders": ORDERS}
    for level in ("coarse", "fine"):
        found = samples(wiki_dir, coded, level)
        part: dict = {name: summary([r["kind"] for r in rows]) for name, rows in found.items()}
        groups: dict = {}
        for r in found["all"]:
            groups.setdefault(f"{r['model']} | {r['band']}", []).append(r["kind"])
            groups.setdefault(r["model"], []).append(r["kind"])
        part["by_group"] = {name: summary(kinds) for name, kinds in sorted(groups.items())}
        result[level] = part
        c = part["all"]["chao1"]
        click.echo(f"{level}: {part['all']['draws']} draws, {c['observed']} kinds, f1 {c['f1']}, "
                   f"Chao1 {c['estimate']:.1f} ({c['low']:.1f}-{c['high']:.1f}), "
                   f"coverage {part['all']['coverage']:.4f}")  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, sort_keys=True) + "\n")  # one line: the file is data


if __name__ == "__main__":
    main()
