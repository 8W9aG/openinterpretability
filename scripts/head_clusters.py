"""Test P1 of #8936: do heads that took more rounds to verify split into clusters more?

The script reads each head in the registry that has a VERIFIED record. It runs the
measure of :mod:`openinterpretability.harness.readouts.head_clusters` on the head's first record.
Those are the top examples that the first proposer saw. Then it compares two groups of
heads: those VERIFIED in round one, and those that needed more rounds.

The measure is the margin: the best set's cluster score minus its null. The test is a
one-sided Mann–Whitney U (more rounds, higher margin), with a permutation p-value. The
issue's plan fixed the test before the run. The null and the size floor changed after
the first run (``docs/analyses/head-clusters.md``).

    uv run python scripts/head_clusters.py --out docs/analyses/head-clusters.jsonl
"""

from __future__ import annotations

import argparse
import gc
import json
from collections.abc import Sequence
from pathlib import Path

import torch

from openinterpretability.core.paths import DEFAULT_WIKI_DIR, experiments_dir
from openinterpretability.core.records.evidence import resolved_text
from openinterpretability.core.schemas import AuditRecord

VERIFIED = "VERIFIED"
PERMUTATIONS = 20_000


def head_units(wiki_dir: Path = DEFAULT_WIKI_DIR) -> dict[Path, list[Path]]:
    """Each head's folder, with its records in time order (their names are timestamps).

    Args:
        wiki_dir: The wiki, whose ``experiments`` folder holds the records.
    """
    units: dict[Path, list[Path]] = {}
    for path in sorted(experiments_dir(wiki_dir).glob("*/L*/H*/*.json")):
        units.setdefault(path.parent, []).append(path)
    return units


def rounds_to_verified(statuses: Sequence[str | None]) -> int | None:
    """The round of a unit's first VERIFIED verdict, from 1; None when it has none.

    Args:
        statuses: Each round's verdict, in time order; None for a round with no verdict.

    Examples:
        >>> rounds_to_verified(["NEEDS_REVISION", "VERIFIED", "REJECTED"])
        2
        >>> rounds_to_verified(["REJECTED"]) is None
        True
    """
    for i, status in enumerate(statuses, 1):
        if status == VERIFIED:
            return i
    return None


def mann_whitney(high: Sequence[float], low: Sequence[float], seed: int = 0) -> dict:
    """One-sided Mann–Whitney U that ``high`` tends to exceed ``low``.

    U counts the pairs where ``high`` wins, with a tie as one half. ``auc`` is U over the
    number of pairs. The p-value is the share of label permutations whose U is at least
    the observed one.

    Args:
        high: The values that the test expects to be higher.
        low: The other values.
        seed: The seed of the permutations.

    Examples:
        >>> mann_whitney([3.0, 4.0], [1.0, 2.0])["auc"]
        1.0
    """
    a, b = torch.tensor(high, dtype=torch.float64), torch.tensor(low, dtype=torch.float64)
    observed = _u(a, b)
    pooled = torch.cat([a, b])
    generator = torch.Generator().manual_seed(seed)
    hits = 0
    for _ in range(PERMUTATIONS):
        order = torch.randperm(len(pooled), generator=generator)
        hits += _u(pooled[order[: len(a)]], pooled[order[len(a) :]]) >= observed
    return {
        "u": observed,
        "auc": round(observed / (len(a) * len(b)), 6),
        "p": round((hits + 1) / (PERMUTATIONS + 1), 6),
    }


def _u(a: torch.Tensor, b: torch.Tensor) -> float:
    """Mann–Whitney U: the pairs where ``a`` wins, with a tie as one half.

    Args:
        a: The first group's values.
        b: The second group's values.
    """
    diff = a[:, None] - b[None, :]
    return float((diff > 0).sum() + 0.5 * (diff == 0).sum())


def summarize(rows: Sequence[dict]) -> dict:
    """P1's numbers: each group's size, mean margin and share above the null, and the test.

    Args:
        rows: The heads' rows from :func:`measure`.
    """
    groups = {"round one": [r for r in rows if r["rounds"] == 1]}
    groups["more rounds"] = [r for r in rows if r["rounds"] > 1]
    out = {
        name: {
            "heads": len(g),
            "mean_margin": round(sum(r["margin"] for r in g) / len(g), 6) if g else None,
            "above_null": sum(r["clustered"] is not None for r in g),
        }
        for name, g in groups.items()
    }
    if groups["round one"] and groups["more rounds"]:
        margins = {name: [r["margin"] for r in g] for name, g in groups.items()}
        out["test"] = mann_whitney(margins["more rounds"], margins["round one"])
    return out


def measure(records: Sequence[Path], device: str, runners: dict) -> dict | None:
    """One head's row: its rounds to VERIFIED and the clusters of its first record.

    Args:
        records: The head's records, in time order.
        device: Where the model runs.
        runners: The loaded model, by name. It holds one model at a time.
    """
    from openinterpretability.cli import _load_unit_runner
    from openinterpretability.harness.readouts.head_clusters import head_clusters

    loaded = [AuditRecord.model_validate_json(resolved_text(p.read_text())) for p in records]
    rounds = rounds_to_verified([r.verdict.status if r.verdict else None for r in loaded])
    if rounds is None:
        return None
    sub = loaded[0].submission
    ident = sub.identifier
    if ident.model_name not in runners:
        runners.clear()  # one model at a time, so the largest fits on the GPU
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        dtype = "bfloat16" if device == "cuda" else "float32"  # a 1.5B model needs it
        runners[ident.model_name] = _load_unit_runner(ident, device, dtype, None)
    found = head_clusters(runners[ident.model_name], ident.layer, ident.head_idx, sub.top_examples)
    if found is None:
        return None
    best = max(found.scores, key=lambda s: s.score - s.null)
    return {
        "model": ident.model_name,
        "layer": ident.layer,
        "head": ident.head_idx,
        "record": str(records[0]),
        "rounds": rounds,
        "examples": len(sub.top_examples),
        "pairs": found.pairs,
        "scores": {s.vectors: {"score": s.score, "null": s.null, "k": s.k} for s in found.scores},
        "best": best.vectors,
        "margin": round(best.score - best.null, 6),
        "clustered": found.clustered,
        "cluster_sizes": [c.size for c in found.clusters],
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Measure every verified head, and write its rows and the summary.

    Args:
        argv: The command-line arguments; None reads ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wiki-dir", type=Path, default=DEFAULT_WIKI_DIR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    runners: dict = {}
    rows = []
    for folder, records in head_units(args.wiki_dir).items():
        row = measure(records, args.device, runners)
        print(
            folder, "skipped" if row is None else f"rounds {row['rounds']} margin {row['margin']}"
        )
        if row is not None:
            rows.append(row)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = summarize(rows)
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
