"""Summarise the fitted directions of ``scripts/fitted_directions.py`` (#7349).

Each row is one VERIFIED pole and one other model. The rows split by whether the pole has a
sister in that model, and by whether the two models are of one family. A pole is *matched* by
a fitted direction when two things hold. Its test r is at least :data:`MIN_FIT`. It is also at
least :data:`MIN_GAIN` above the same fit on random weights. Both cuts were fixed before the
run, in the plan on the issue.

    uv run python scripts/fitted_directions_stats.py            # writes the summary
    uv run python scripts/fitted_directions_stats.py --check    # fails if it is stale
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from openinterpretability.crossmodel.sisters import MIN_PROMPT_PEARSON, load_rows  # noqa: E402

ROWS = ROOT / "docs" / "analyses" / "fitted-directions.jsonl"
SISTERS = ROOT / "docs" / "analyses" / "sister-neurons.jsonl"
OUT = ROOT / "docs" / "analyses" / "fitted-directions.json"
MIN_FIT = MIN_PROMPT_PEARSON
MIN_GAIN = 0.1
DRAWS = 2000
SEED = 7349
MEASURES = ("fit", "neuron", "rotated", "random", "token")
# The models of one family share their tokenizer.
FAMILY = {
    "EleutherAI--pythia-70m": "Pythia",
    "Qwen--Qwen2.5-0.5B": "Qwen",
    "Qwen--Qwen2.5-1.5B": "Qwen",
    "openai-community--gpt2": "GPT-2",
    "stanford-crfm--arwen-gpt2-medium-x21": "GPT-2",
}


def source_of(row: dict) -> str:
    """Give the slug of the model that a row's pole is in.

    Args:
        row: An output row of ``fitted_directions.py``.

    Returns:
        The model's slug.

    >>> source_of({"slug": "openai-community--gpt2/L3/N1037-positive"})
    'openai-community--gpt2'
    """
    return row["slug"].split("/")[0]


def same_family(row: dict) -> bool:
    """Tell if a row's two models are of one family.

    Args:
        row: An output row of ``fitted_directions.py``.

    Returns:
        True when they are.

    >>> same_family({"slug": "Qwen--Qwen2.5-0.5B/L0/N1-positive", "other": "Qwen/Qwen2.5-1.5B"})
    True
    """
    return FAMILY[source_of(row)] == FAMILY[row["other"].replace("/", "--")]


def matched(row: dict) -> bool:
    """Tell if a fitted direction matches the pole, by the two cuts of the plan.

    Args:
        row: An output row of ``fitted_directions.py``.

    Returns:
        True when both cuts hold.

    >>> [matched({"fit": f, "random": r}) for f, r in ((0.6, 0.2), (0.6, 0.55), (0.4, 0.0))]
    [True, False, False]
    """
    return row["fit"] >= MIN_FIT and row["fit"] - row["random"] >= MIN_GAIN


def beyond_token(row: dict) -> bool:
    """Tell if a matched pole also beats its token baseline by :data:`MIN_GAIN`.

    This cut is not in the plan. It was added after the first pair's rows showed that the
    token alone predicts many poles well.

    Args:
        row: An output row of ``fitted_directions.py``.

    Returns:
        True when the pole is matched and beats the token.

    >>> [beyond_token({"fit": 0.6, "random": 0.2, "token": t}) for t in (0.3, 0.55)]
    [True, False]
    """
    return matched(row) and row["fit"] - row["token"] >= MIN_GAIN


def interval(rows: Sequence[dict], draws: int = DRAWS, seed: int = SEED) -> list[float]:
    """Give a 95% bootstrap interval of the matched share, with the poles resampled.

    A pole has a row for each other model. So a draw takes all the rows of a pole together.

    Args:
        rows: The rows of one group.
        draws: How many resamples.
        seed: The generator's seed.

    Returns:
        The 2.5% and 97.5% quantiles.
    """
    by_pole: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        by_pole[row["slug"]].append(matched(row))
    poles = [(sum(flags), len(flags)) for _, flags in sorted(by_pole.items())]
    rng = random.Random(seed)
    shares = []
    for _ in range(draws):
        drawn = rng.choices(poles, k=len(poles))
        shares.append(sum(hit for hit, _ in drawn) / sum(n for _, n in drawn))
    shares.sort()
    return [round(shares[int(q * (draws - 1))], 4) for q in (0.025, 0.975)]


def describe(rows: Sequence[dict]) -> dict:
    """Summarise one group of rows.

    Args:
        rows: The rows, at least one.

    Returns:
        The counts, the median of each measure, the shares, and the interval of the matched
        share.
    """
    share = lambda test: round(sum(map(test, rows)) / len(rows), 4)  # noqa: E731
    poles = len({r["slug"] for r in rows})
    return {
        "rows": len(rows),
        "poles": poles,
        **{f"median_{m}": round(statistics.median(r[m] for r in rows), 4) for m in MEASURES},
        "fit_at_least_cut": share(lambda r: r["fit"] >= MIN_FIT),
        "neuron_at_least_cut": share(lambda r: r["neuron"] >= MIN_FIT),
        "random_at_least_cut": share(lambda r: r["random"] >= MIN_FIT),
        "fit_above_neuron": share(lambda r: r["fit"] > r["neuron"]),
        "fit_above_token": share(lambda r: r["fit"] > r["token"]),
        "matched": share(matched),
        "matched_interval": interval(rows),
        "beyond_token": share(beyond_token),
        "poles_matched_anywhere": round(len({r["slug"] for r in rows if matched(r)}) / poles, 4),
    }


def summarise(rows: Sequence[dict], sisters: set[tuple[str, str]]) -> dict:
    """Summarise every group: by family, by pair, and by sister.

    Args:
        rows: The output rows of ``fitted_directions.py``.
        sisters: The ``(slug, other)`` pairs that have a sister.

    Returns:
        ``{group: {"sister" or "none": summary}}``. An empty group is left out. The group
        ``across families, never`` has the poles with no sister in any other family. Two more
        groups split it at layer 0, where a pole mostly reads the token.
    """
    found = {r["slug"] for r in rows if (r["slug"], r["other"]) in sisters and not same_family(r)}
    groups: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        kind = "sister" if (row["slug"], row["other"]) in sisters else "none"
        family = "within family" if same_family(row) else "across families"
        pair = f"{source_of(row)} -> {row['other'].replace('/', '--')}"
        for group in (family, pair):
            groups[group][kind].append(row)
        if not same_family(row) and row["slug"] not in found:
            depth = "layer 0" if "/L0/" in row["slug"] else "later layers"
            for group in ("across families, never", f"across families, never, {depth}"):
                groups[group]["none"].append(row)
    return {
        group: {kind: describe(members) for kind, members in sorted(kinds.items())}
        for group, kinds in sorted(groups.items())
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Write the summary, or check that it is current.

    Args:
        argv: The command line, or ``None`` for the process's own.

    Returns:
        1 when ``--check`` finds a stale summary, else 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=Path, default=ROWS)
    parser.add_argument("--sisters", type=Path, default=SISTERS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true", help="fail if the summary is stale")
    args = parser.parse_args(argv)
    rows = [json.loads(line) for line in args.rows.read_text().splitlines()]
    with_sister = {
        (row.slug, row.other) for rs in load_rows(args.sisters).values() for row in rs if row.sister
    }
    groups = summarise(rows, with_sister).items()
    # One line for each group keeps the file short.
    lines = (f" {json.dumps(group)}: {json.dumps(kinds)}" for group, kinds in groups)
    text = "{\n" + ",\n".join(lines) + "\n}\n"
    if args.check:
        stale = not args.out.exists() or args.out.read_text() != text
        print(f"{args.out} is {'stale' if stale else 'current'}")
        return int(stale)
    args.out.write_text(text)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
