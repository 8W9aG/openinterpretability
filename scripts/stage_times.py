"""Each stage's wall time over the newest records, by the agent product that ran it (#4103).

Every record keeps ``submission.provenance.costs``. Its ``stages`` hold each command
stage's wall time, and its ``llm_calls`` hold each LLM call's agent, model and tokens. A
stage named for an agent (``proposer``, ``reviewer`` or ``judge``) is the time that agent
took. This prints a Markdown table: each stage's median and spread over the newest
``--last`` records. The agent stages are split by the model that answered them::

    uv run python scripts/stage_times.py --last 500 > /tmp/stages.md

``docs/analyses/perf.md`` (*Stage times*) holds its output.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

import click

AGENTS = ("proposer", "reviewer", "judge")  # stages that an LLM agent runs


def quantile(values: list[float], q: float) -> float:
    """The ``q`` quantile of ``values``, by the nearest rank.

    Args:
        values: The values; not empty.
        q: The quantile, from 0 to 1.

    Returns:
        The value at that rank.

    >>> quantile([1.0, 2.0, 3.0, 4.0, 5.0], 0.5), quantile([4.0, 1.0], 0.0)
    (3.0, 1.0)
    """
    ordered = sorted(values)
    return ordered[round(q * (len(ordered) - 1))]


def product(model: str) -> str:
    """A short name for the product that answered: the model without its ``external/``.

    Args:
        model: The recorded model, for example ``external/claude-opus-5-5``.

    Returns:
        The name, for example ``claude-opus-5-5``.

    >>> product("external/deepseek-flash"), product("anthropic/claude-haiku-5-5")
    ('deepseek-flash', 'claude-haiku-5-5')
    """
    return model.split("/", 1)[-1]


def stage_rows(record: dict) -> list[tuple[str, float, int]]:
    """One record's stages as ``(label, seconds, completion tokens)``.

    An agent stage is labelled with its product, as ``proposer (deepseek-flash)``. The
    n-th stage of an agent pairs with the n-th LLM call of that agent. Other stages keep
    their name and have 0 tokens.

    Args:
        record: An experiment record.

    Returns:
        The labelled stages, in order.

    >>> costs = {"stages": [{"stage": "scan", "seconds": 3.0},
    ...                     {"stage": "judge", "seconds": 9.0}],
    ...          "llm_calls": [{"agent": "judge", "model": "external/m", "completion_tokens": 5}]}
    >>> stage_rows({"submission": {"provenance": {"costs": costs}}})
    [('scan', 3.0, 0), ('judge (m)', 9.0, 5)]
    """
    costs = record["submission"]["provenance"].get("costs") or {}
    calls: dict[str, list[dict]] = defaultdict(list)
    for call in costs.get("llm_calls", []):
        calls[call["agent"]].append(call)
    seen: dict[str, int] = defaultdict(int)
    rows = []
    for stage in costs.get("stages", []):
        name = stage["stage"]
        if name in AGENTS and seen[name] < len(calls[name]):
            call = calls[name][seen[name]]
            seen[name] += 1
            label = f"{name} ({product(call['model'])})"
            rows.append((label, stage["seconds"], call.get("completion_tokens") or 0))
        else:
            rows.append((name, stage["seconds"], 0))
    return rows


def table(records: list[dict], least: int = 10) -> str:
    """The Markdown table of each stage's median and spread over ``records``.

    Args:
        records: Experiment records.
        least: The fewest stages a row needs; rarer ones are left out.

    Returns:
        The table, slowest median first.
    """
    seconds: dict[str, list[float]] = defaultdict(list)  # each label's times, over records
    tokens: dict[str, list[int]] = defaultdict(list)
    for record in records:
        for label, secs, toks in stage_rows(record):
            seconds[label].append(secs)
            tokens[label].append(toks)
    lines = [
        "| Stage | n | Median | 10th–90th percentile | Median completion tokens |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    kept = [k for k, v in seconds.items() if len(v) >= least]
    for label in sorted(kept, key=lambda k: -statistics.median(seconds[k])):
        values = seconds[label]
        toks = statistics.median(tokens[label]) if label.split(" ")[0] in AGENTS else None
        lines.append(
            f"| `{label}` | {len(values)} | {statistics.median(values):,.1f} s | "
            f"{quantile(values, 0.1):,.1f}–{quantile(values, 0.9):,.1f} s | "
            f"{f'{toks:,.0f}' if toks is not None else '—'} |"
        )
    return "\n".join(lines)


@click.command()
@click.option("--wiki-dir", type=click.Path(exists=True, path_type=Path), default="wiki")
@click.option("--last", type=int, default=500, show_default=True, help="The newest records.")
def main(wiki_dir: Path, last: int) -> None:
    """Print the stage table for the newest ``--last`` records that record their costs.

    Args:
        wiki_dir: The registry.
        last: How many of the newest records to read.
    """
    records = []
    for path in (wiki_dir / "experiments").glob("*/L*/*/*.json"):
        record = json.loads(path.read_text())
        if record["submission"]["provenance"].get("costs"):
            records.append(record)
    records.sort(key=lambda r: r["verdict"]["timestamp"], reverse=True)
    newest = records[:last]
    span = f"{newest[-1]['verdict']['timestamp'][:10]} to {newest[0]['verdict']['timestamp'][:10]}"
    click.echo(f"{len(newest)} records, {span}\n")
    click.echo(table(newest))


if __name__ == "__main__":
    main()
