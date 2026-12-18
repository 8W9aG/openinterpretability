"""Test if the layers with a higher pass rate keep more explanations under fine-tuning (#7340).

The question comes from Lehman and Stanley (2026), who find that networks with unified,
factored representations forget less. Suppose that a high pass rate marks a more factored
layer. Then the layers of Qwen2.5-0.5B with a higher pass rate keep more explanations.

All the inputs are stored data. This script runs no model:

* The pass rate of each layer: the ``layer`` rows of ``docs/analyses/registry-stats.jsonl``.
  The first reading is the main measure, and the standing share is the second.
* The keeps after instruction tuning: the ``pole`` rows of ``papers/fisher-keep/``.
* The keeps after each stage of ``papers/sequential-tuning/``, for both arms.
* The token-set label of each pole: the ``pole`` rows of ``papers/token-set-ceiling/``.

For each outcome, the script gives the Spearman correlation across the layers, a percentile
bootstrap interval that resamples the layers, and a permutation p-value. Then it controls for
the token-set label in two ways. The partial correlation removes each layer's token-set share.
The second way drops the token-set poles and computes the keep share again.

    uv run python scripts/layer_pass_keep.py            # writes docs/analyses/layer-pass-keep.jsonl
    uv run python scripts/layer_pass_keep.py --check    # fails if the file is stale
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openinterpretability.interference import fisher as fisher_stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen2.5-0.5B"
LAYERS = 24
STATS = ROOT / "docs" / "analyses" / "registry-stats.jsonl"
FISHER = ROOT / "papers" / "fisher-keep" / "results.jsonl"
SEQUENTIAL = ROOT / "papers" / "sequential-tuning" / "results.jsonl"
TOKEN_SET = ROOT / "papers" / "token-set-ceiling" / "results.jsonl"
OUT = ROOT / "docs" / "analyses" / "layer-pass-keep.jsonl"
RESAMPLES = 10_000
SEED = 7340
LEXICAL = "token-set"  # the token-set label of papers/token-set-ceiling/


def spearman(x: list[float], y: list[float]) -> float:
    """Give the Spearman correlation, from the package, with NaN in place of ``None``.

    Args:
        x: The first list.
        y: The second list, as long as ``x``.

    Returns:
        The rank correlation, from -1 to 1, or NaN when a list is constant.

    Examples:
        >>> round(spearman([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]), 6)
        -1.0
        >>> math.isnan(spearman([1.0, 1.0], [1.0, 2.0]))
        True
    """
    value = fisher_stats.spearman(x, y)
    return math.nan if value is None else value


def partial_spearman(x: list[float], y: list[float], z: list[float]) -> float:
    """Give the Spearman correlation of ``x`` and ``y`` with ``z`` held fixed.

    Args:
        x: The first list.
        y: The second list.
        z: The covariate to hold fixed.

    Returns:
        The partial rank correlation, or NaN when ``z`` explains a list fully.

    Examples:
        >>> math.isnan(partial_spearman([1.0, 2.0, 3.0], [1.0, 3.0, 2.0], [1.0, 2.0, 3.0]))
        True
    """
    value = fisher_stats.partial_spearman(x, y, z)
    return math.nan if value is None else value


def percentile(values: list[float], q: float) -> float:
    """Give the ``q`` quantile of the values, by linear interpolation.

    Args:
        values: The values, in any order. There must be at least one.
        q: The quantile, from 0 to 1.

    Returns:
        The interpolated quantile.

    Examples:
        >>> percentile([1.0, 2.0, 3.0, 4.0], 0.5)
        2.5
        >>> percentile([5.0], 0.975)
        5.0
    """
    data = sorted(values)
    position = q * (len(data) - 1)
    low = math.floor(position)
    high = min(low + 1, len(data) - 1)
    return data[low] + (data[high] - data[low]) * (position - low)


def bootstrap(
    statistic: Callable[..., float], columns: list[list[float]], resamples: int, seed: int
) -> tuple[list[float], int]:
    """Resample the rows (layers) with replacement, and give a 95% percentile interval.

    A resample whose statistic is NaN (for example, one with a constant column) is left out.

    Args:
        statistic: A function of the columns, such as :func:`spearman`.
        columns: Lists of the same length, one value per layer.
        resamples: How many resamples to draw.
        seed: The seed of the random draws.

    Returns:
        The interval as ``[low, high]``, and the count of resamples that gave a number.
    """
    rng = random.Random(seed)
    n = len(columns[0])
    found = []
    for _ in range(resamples):
        rows = [rng.randrange(n) for _ in range(n)]
        value = statistic(*[[column[i] for i in rows] for column in columns])
        if not math.isnan(value):
            found.append(value)
    if not found:
        return [math.nan, math.nan], 0
    return [round(percentile(found, 0.025), 4), round(percentile(found, 0.975), 4)], len(found)


def permutation_p(
    statistic: Callable[..., float], columns: list[list[float]], resamples: int, seed: int
) -> float:
    """Give the two-sided permutation p-value of the statistic.

    The second column is shuffled, so the pairing of pass rate and keep share is broken. Any
    other columns, such as a covariate, stay with the first column.

    Args:
        statistic: A function of the columns, such as :func:`spearman`.
        columns: Lists of the same length, one value per layer. The second is shuffled.
        resamples: How many shuffles to draw.
        seed: The seed of the shuffles.

    Returns:
        The p-value with the +1 correction, or 1.0 when the observed statistic is NaN.

    Examples:
        >>> permutation_p(spearman, [[1.0, 2.0], [1.0, 1.0]], 10, 0)
        1.0
    """
    observed = statistic(*columns)
    if math.isnan(observed):
        return 1.0
    rng = random.Random(seed)
    shuffled = list(columns[1])
    extreme = 0
    for _ in range(resamples):
        rng.shuffle(shuffled)
        value = statistic(columns[0], shuffled, *columns[2:])
        if not math.isnan(value) and abs(value) >= abs(observed) - 1e-12:
            extreme += 1
    return round((extreme + 1) / (resamples + 1), 4)


def read_rows(path: Path) -> list[dict]:
    """Read the rows of a JSON-lines file.

    Args:
        path: The file to read.

    Returns:
        One dict for each line that is not blank.
    """
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def pass_rates(rows: Iterable[dict]) -> dict[str, list[float]]:
    """Give the first-reading and standing shares VERIFIED of each layer of :data:`MODEL`.

    Args:
        rows: The rows of ``registry-stats.jsonl``.

    Returns:
        Lists by layer: ``first`` and ``standing`` shares, and the ``units`` audited.

    Examples:
        >>> rows = [{"table": "layer", "model": MODEL, "layer": 1, "units": 4,
        ...          "first_verified": 1, "standing_verified": 2},
        ...         {"table": "layer", "model": MODEL, "layer": 0, "units": 2,
        ...          "first_verified": 2, "standing_verified": 2},
        ...         {"table": "layer", "model": "other", "layer": 0, "units": 1,
        ...          "first_verified": 0, "standing_verified": 0}]
        >>> pass_rates(rows)
        {'first': [1.0, 0.25], 'standing': [1.0, 0.5], 'units': [2, 4]}
    """
    layer_rows = sorted(
        (r for r in rows if r.get("table") == "layer" and r.get("model") == MODEL),
        key=lambda r: r["layer"],
    )
    return {
        "first": [r["first_verified"] / r["units"] for r in layer_rows],
        "standing": [r["standing_verified"] / r["units"] for r in layer_rows],
        "units": [r["units"] for r in layer_rows],
    }


def outcomes(fisher: Iterable[dict], sequential: Iterable[dict]) -> dict[str, list[dict]]:
    """Collect the keep of each pole for each outcome, as ``{"slug", "layer", "keeps"}`` rows.

    The outcomes are ``instruct`` and ``instruct_chat`` from the fisher-keep paper, and
    ``<arm>_stage<n>`` from the sequential-tuning paper. The base arm's stage 0 is the
    reproduction, so it is not an outcome. A pole that fails it does not reproduce, and that
    paper leaves it out of every stage. This function leaves it out too.

    Args:
        fisher: The rows of the fisher-keep paper's ``results.jsonl``.
        sequential: The rows of the sequential-tuning paper's ``results.jsonl``.

    Returns:
        The pole rows of each outcome, by the outcome's name.

    Examples:
        >>> fk = [{"table": "pole", "slug": "a", "layer": 0, "keeps": True,
        ...        "keeps_chat": False}]
        >>> seq = [{"table": "pole", "arm": "base", "stage": 0, "slug": "a", "layer": 0,
        ...         "keeps": True},
        ...        {"table": "pole", "arm": "base", "stage": 0, "slug": "b", "layer": 0,
        ...         "keeps": False},
        ...        {"table": "pole", "arm": "base", "stage": 1, "slug": "a", "layer": 0,
        ...         "keeps": False},
        ...        {"table": "pole", "arm": "base", "stage": 1, "slug": "b", "layer": 0,
        ...         "keeps": True}]
        >>> result = outcomes(fk, seq)
        >>> sorted(result)
        ['base_stage1', 'instruct', 'instruct_chat']
        >>> [p["slug"] for p in result["base_stage1"]]
        ['a']
    """
    # The sequential rows are read twice: once to find the reproduced poles, then to collect.
    sequential = list(sequential)
    reproduced = {
        r["slug"]
        for r in sequential
        if r.get("table") == "pole" and r["arm"] == "base" and r["stage"] == 0 and r["keeps"]
    }
    # One fisher-keep pole row gives two outcomes: plain text and the chat template.
    out: dict[str, list[dict]] = {"instruct": [], "instruct_chat": []}
    for row in fisher:
        if row.get("table") != "pole":
            continue
        out["instruct"].append({"slug": row["slug"], "layer": row["layer"], "keeps": row["keeps"]})
        out["instruct_chat"].append(
            {"slug": row["slug"], "layer": row["layer"], "keeps": row["keeps_chat"]}
        )
    for row in sequential:
        if row.get("table") != "pole" or (row["arm"] == "base" and row["stage"] == 0):
            continue
        if row["slug"] not in reproduced:
            continue
        key = f"{row['arm']}_stage{row['stage']}"
        out.setdefault(key, []).append(
            {"slug": row["slug"], "layer": row["layer"], "keeps": row["keeps"]}
        )
    return out


def labels(rows: Iterable[dict]) -> dict[str, str]:
    """Give the token-set label of each pole of :data:`MODEL`, by slug.

    Args:
        rows: The rows of the token-set-ceiling paper's ``results.jsonl``.

    Returns:
        The label of each pole, by slug.

    Examples:
        >>> labels([{"table": "pole", "model": MODEL, "slug": "a", "label": "context"},
        ...         {"table": "pole", "model": "other", "slug": "b", "label": "mixed"}])
        {'a': 'context'}
    """
    return {
        r["slug"]: r["label"] for r in rows if r.get("table") == "pole" and r.get("model") == MODEL
    }


def by_layer(poles: list[dict], keep: Callable[[dict], bool] = lambda _: True) -> list[dict]:
    """Count the poles and the keeps in each layer, for the poles that ``keep`` accepts.

    Args:
        poles: Rows with ``layer`` and ``keeps``.
        keep: Which poles to count. The default counts all of them.

    Returns:
        One count row for each of the :data:`LAYERS` layers.

    Examples:
        >>> by_layer([{"layer": 0, "keeps": True}, {"layer": 0, "keeps": False}])[0]
        {'layer': 0, 'poles': 2, 'keeps': 1}
        >>> by_layer([{"layer": 0, "keeps": True}], lambda p: False)[0]
        {'layer': 0, 'poles': 0, 'keeps': 0}
    """
    counts = [{"layer": layer, "poles": 0, "keeps": 0} for layer in range(LAYERS)]
    for pole in poles:
        if keep(pole):
            counts[pole["layer"]]["poles"] += 1
            counts[pole["layer"]]["keeps"] += int(pole["keeps"])
    return counts


def token_set_share(poles: list[dict], label: dict[str, str]) -> list[float]:
    """Give the share of each layer's labelled poles that are token-set poles.

    A layer with no labelled pole gets NaN.

    Args:
        poles: Rows with ``slug`` and ``layer``.
        label: The label of each pole, by slug, from :func:`labels`.

    Returns:
        One share for each of the :data:`LAYERS` layers.

    Examples:
        >>> token_set_share([{"slug": "a", "layer": 0}, {"slug": "b", "layer": 0}],
        ...                 {"a": "token-set", "b": "context"})[:2]
        [0.5, nan]
    """
    labelled = [0] * LAYERS
    token = [0] * LAYERS
    for pole in poles:
        if pole["slug"] in label:
            labelled[pole["layer"]] += 1
            token[pole["layer"]] += int(label[pole["slug"]] == LEXICAL)
    return [t / n if n else math.nan for t, n in zip(token, labelled, strict=True)]


def correlate(
    name: str, x: list[float], y: list[float], z: list[float] | None, resamples: int, seed: int
) -> dict:
    """Give one result row: the correlation, its interval and its p-value.

    With ``z``, the statistic is :func:`partial_spearman`; else it is :func:`spearman`. A
    layer with a NaN value in any column is left out.

    Args:
        name: The test's name, written to the row.
        x: The pass rate of each layer.
        y: The keep share of each layer.
        z: The token-set share of each layer, or ``None`` for no control.
        resamples: How many resamples and shuffles to draw.
        seed: The seed of the bootstrap. The shuffles use ``seed + 1``.

    Returns:
        The row: the test, the layers used, ρ, its interval and its p-value.
    """
    columns = [x, y] if z is None else [x, y, z]
    rows = [i for i in range(len(x)) if not any(math.isnan(c[i]) for c in columns)]
    columns = [[c[i] for i in rows] for c in columns]
    statistic = spearman if z is None else partial_spearman
    ci, used = bootstrap(statistic, columns, resamples, seed)
    return {
        "test": name,
        "layers": len(rows),
        "rho": round(statistic(*columns), 4),
        "ci95": ci,
        "resamples_used": used,
        "p": permutation_p(statistic, columns, resamples, seed + 1),
    }


def outcome_rows(
    outcome: str, poles: list[dict], rates: dict, label: dict[str, str], resamples: int
) -> list[dict]:
    """Give one outcome's rows: one ``layer`` row per layer, then its six ``test`` rows.

    Each ``test`` row names the pass-rate measure, the outcome and the control:
    ``none``, ``partial`` (the token-set share held fixed) or ``no_token_set`` (keep share
    over the context and mixed poles only).

    Args:
        outcome: The outcome's name.
        poles: The outcome's pole rows, from :func:`outcomes`.
        rates: The pass rates, from :func:`pass_rates`.
        label: The label of each pole, from :func:`labels`.
        resamples: How many resamples and shuffles to draw.

    Returns:
        The outcome's ``layer`` rows, then its ``test`` rows.
    """
    share = token_set_share(poles, label)
    everyone = by_layer(poles)
    no_token = by_layer(poles, lambda p: label.get(p["slug"], LEXICAL) != LEXICAL)
    rows = [
        {"table": "layer", "outcome": outcome, "layer": layer,
         "first_pass": round(rates["first"][layer], 4),
         "standing_pass": round(rates["standing"][layer], 4),
         "poles": everyone[layer]["poles"], "keeps": everyone[layer]["keeps"],
         "token_set_share": None if math.isnan(share[layer]) else round(share[layer], 4),
         "no_token_set_poles": no_token[layer]["poles"],
         "no_token_set_keeps": no_token[layer]["keeps"]}
        for layer in range(LAYERS)
    ]  # fmt: skip
    keep_all = [c["keeps"] / c["poles"] if c["poles"] else math.nan for c in everyone]
    keep_ctx = [c["keeps"] / c["poles"] if c["poles"] else math.nan for c in no_token]
    for measure in ("first", "standing"):
        for control, y, z in (
            ("none", keep_all, None),
            ("partial", keep_all, share),
            ("no_token_set", keep_ctx, None),
        ):
            name = f"{measure}:{outcome}:{control}"
            rows.append(
                {"table": "test", "measure": measure, "outcome": outcome, "control": control,
                 "poles": sum(c["poles"] for c in everyone),
                 **correlate(name, rates[measure], y, z, resamples, SEED)}
            )  # fmt: skip
    return rows


def analyse(
    stats: list[dict], fisher: list[dict], sequential: list[dict], token: list[dict],
    resamples: int = RESAMPLES,
) -> list[dict]:  # fmt: skip
    """Give the result rows: a ``summary`` row, then each outcome's :func:`outcome_rows`.

    Args:
        stats: The rows of ``registry-stats.jsonl``.
        fisher: The rows of the fisher-keep paper.
        sequential: The rows of the sequential-tuning paper.
        token: The rows of the token-set-ceiling paper.
        resamples: How many resamples and shuffles to draw for each test.

    Returns:
        The rows of the result file.
    """
    rates = pass_rates(stats)
    label = labels(token)
    rows: list[dict] = [
        {"table": "summary", "model": MODEL, "layers": LAYERS,
         "audited_units": sum(rates["units"]), "labelled_poles": len(label),
         "resamples": resamples, "seed": SEED}
    ]  # fmt: skip
    for outcome, poles in outcomes(fisher, sequential).items():
        rows.extend(outcome_rows(outcome, poles, rates, label, resamples))
    return rows


def render(resamples: int = RESAMPLES) -> str:
    """Read the stored inputs and give the result file's text.

    Args:
        resamples: How many resamples and shuffles to draw for each test.

    Returns:
        The text of the result file, one JSON row per line.
    """
    inputs = [read_rows(path) for path in (STATS, FISHER, SEQUENTIAL, TOKEN_SET)]
    rows = analyse(*inputs, resamples)
    return "".join(json.dumps(row) + "\n" for row in rows)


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
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    args = parser.parse_args(argv)
    text = render(args.resamples)
    if args.check:
        if not args.out.exists() or args.out.read_text() != text:
            print(f"{args.out}: stale; run scripts/layer_pass_keep.py")
            return 1
        return 0
    args.out.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
