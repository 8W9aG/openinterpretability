"""Probe hardness: do VERIFIED records hold when a different reviewer writes new probes?

Issue #3208, docs/analyses/probe-hardness.md. Reproduction runs a record's own probes
again, so it can't tell whether those probes were hard. Here a random sample of VERIFIED
records is reviewed again with new probes by a reviewer model that the maintainer chose.
The report gives the share that stays VERIFIED ("holds"), per contributor and per
original reviewer model.

The maintainer chose these on 2026-12-03. Each original reviewer with 20 or more VERIFIED
records gives 20 records, at most one per unit. Claude Sonnet 5.5 reviews them again.
Claude Opus 5.5 reviews the records that Sonnet reviewed.

    uv run python scripts/probe_hardness.py sample          # once: the frozen sample
    uv run python scripts/probe_hardness.py prepare
    # a neuron-reviewer subagent answers each exchange/probe-hardness/<id>.prompt.md
    uv run python scripts/probe_hardness.py check
    # the same subagent answers each <id>.check.prompt.md by rewriting <id>.probes.json
    uv run python scripts/probe_hardness.py measure
    uv run python scripts/probe_hardness.py report --out docs/analyses/probe-hardness.jsonl
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent))

from openinterpretability.core.paths import DEFAULT_EXCHANGE_DIR, PROBE_HARDNESS_DIR  # noqa: E402

WORK = PROBE_HARDNESS_DIR  # blocked for the reviewer: it holds the original verdicts
EXCHANGE = DEFAULT_EXCHANGE_DIR / "probe-hardness"  # the reviewer's prompts and answers
SAMPLE = WORK / "sample.jsonl"
PROBES = WORK / "probes"  # the answered probe sets, copied from the exchange
RESULTS = WORK / "results"  # one measured result per sampled record
# Protocols whose neuron-pole records have the corpus sample and the confound profile
# that review_probes needs.
PROTOCOLS = ("0.7", "0.8", "0.9", "0.10", "0.11")
MIN_GROUP = 20  # a reviewer group with fewer VERIFIED records is not sampled
PER_GROUP = 20
SONNET, OPUS = "external/claude-sonnet-5-5", "external/claude-opus-5-5"
CONTRIBUTOR_SUFFIX = "-contributor"  # the external contributor's runs (no record has a field)
MAINTAINER, CONTRIBUTOR = "maintainer", "external contributor"
ORIGINAL, REREVIEW = "original", "rereview"


@click.group()
def cli() -> None:
    """Probe hardness."""


# --- sample -------------------------------------------------------------------------


def reviewer_group(model: str) -> str:
    """The reviewer group of a recorded reviewer model name.

    The provider prefix and the ``[1m]`` context variant are dropped, and the spelling
    ``muse-spark-1-3`` is read as ``muse-spark-1.3``. The contributor suffix stays.

    Args:
        model: The verdict's ``reviewer_agent_model``.

    Returns:
        The group's name, for example ``deepseek-flash``.
    """
    name = model.split("/", 1)[-1].removesuffix("[1m]")
    return name.replace("muse-spark-1-3", "muse-spark-1.3")


def contributor_of(group: str) -> str:
    """Who ran the reviews of ``group``: the maintainer or the external contributor.

    Args:
        group: A reviewer group from ``reviewer_group``.
    """
    return CONTRIBUTOR if group.endswith(CONTRIBUTOR_SUFFIX) else MAINTAINER


def rereviewer_for(group: str) -> str:
    """The model that reviews a record of ``group`` again: never the original model.

    Args:
        group: A reviewer group from ``reviewer_group``.
    """
    return OPUS if group == reviewer_group(SONNET) else SONNET


def eligible(wiki_dir: Path) -> list[dict]:
    """Every VERIFIED neuron-pole record under ``PROTOCOLS``, as sampling rows.

    Args:
        wiki_dir: The experiments folder of the wiki.

    Returns:
        One row per record: its path, its unit's folder and its reviewer group.
    """
    rows = []
    for path in sorted(wiki_dir.glob("*/L*/N*/*.json")):
        verdict = json.loads(path.read_text())["verdict"]
        protocol = (verdict.get("policy") or {}).get("protocol_version")
        if verdict["status"] == "VERIFIED" and protocol in PROTOCOLS:
            group = reviewer_group(verdict["reviewer_agent_model"])
            rows.append({"record": str(path), "unit": str(path.parent), "group": group})
    return rows


def draw(rows: list[dict], per_group: int, min_group: int, seed: int) -> list[dict]:
    """A seeded random sample of ``per_group`` records from each large enough group.

    A unit is drawn at most once over all groups. The rows come back in a seeded random
    order, named s00, s01 and so on, so a prompt's name doesn't tell its group.

    Args:
        rows: The rows of :func:`eligible`.
        per_group: The records to draw from each group.
        min_group: The fewest records a group needs to be sampled.
        seed: The seed of the draws and of the order.

    Returns:
        The sampled rows, each with its ``id``, contributor and re-reviewer.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    rng, seen, picked = random.Random(seed), set(), []
    for group in sorted(g for g, members in groups.items() if len(members) >= min_group):
        pool = [r for r in groups[group] if r["unit"] not in seen]
        rng.shuffle(pool)
        for row in pool:
            if row["unit"] in seen:
                continue
            seen.add(row["unit"])
            picked.append(row | {"contributor": contributor_of(group),
                                 "rereviewer": rereviewer_for(group)})  # fmt: skip
            if sum(p["group"] == group for p in picked) == per_group:
                break
    rng.shuffle(picked)
    return [{"id": f"s{i:02d}", **row} for i, row in enumerate(picked)]


@cli.command()
@click.option("--wiki-dir", default="wiki/experiments", type=click.Path(path_type=Path))
@click.option("--per-group", default=PER_GROUP, show_default=True)
@click.option("--seed", default=0, show_default=True)
def sample(wiki_dir, per_group, seed):
    """Write the frozen sample. Refuses to overwrite it.

    Args:
        wiki_dir: The experiments folder of the wiki.
        per_group: The records to draw from each reviewer group.
        seed: The seed of the draws.
    """
    if SAMPLE.exists():
        raise click.ClickException(f"{SAMPLE} exists, and the sample is frozen")
    rows = draw(eligible(wiki_dir), per_group, MIN_GROUP, seed)
    SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE.write_text("".join(json.dumps(r) + "\n" for r in rows))
    click.echo(f"{SAMPLE}: {len(rows)} records")


def load_sample() -> list[dict]:
    """The sample's rows."""
    return [json.loads(line) for line in SAMPLE.open()]


def load_record(row: dict):
    """A sample row's record, validated.

    Args:
        row: A sample row, with the record's path in ``record``.
    """
    from openinterpretability.core.schemas import AuditRecord

    return AuditRecord.model_validate_json(Path(row["record"]).read_text())


# --- reviews ------------------------------------------------------------------------


@cli.command()
def prepare():
    """Write one reviewer prompt per sampled record into exchange/probe-hardness/."""
    from openinterpretability.cli_review import write_review_prompt
    from openinterpretability.core.schemas import MAX_PROBES

    for row in load_sample():
        prompt = EXCHANGE / f"{row['id']}.prompt.md"
        if not prompt.exists():
            write_review_prompt(load_record(row).submission, prompt, MAX_PROBES, False)


@cli.command()
def check():
    """Write the token check of each answered probe set that has none yet.

    The reviewer answers ``<id>.check.prompt.md`` by rewriting ``<id>.probes.json``, as in
    an experiment's review (``neuron-reviewer``, Method step 4).
    """
    from reviewer_drift import valid_probes

    from openinterpretability.cli_review import write_token_check

    for row in load_sample():
        answer = EXCHANGE / f"{row['id']}.probes.json"
        done = EXCHANGE / f"{row['id']}.check.prompt.md"
        if answer.exists() and not done.exists() and valid_probes(answer.read_text()):
            write_token_check(load_record(row).submission, answer)


@cli.command()
def measure():
    """Measure each new probe set, and the record's own probes, under the current code.

    It first copies each valid answered probe set from the exchange into WORK, which is
    committed. A record with a result is skipped.
    """
    from null_calibration import review_probes
    from reviewer_drift import collect, valid_probes

    from openinterpretability.agents.reviewer import ProbeSet, probes_from_verdict
    from openinterpretability.cli import _load_runner
    from openinterpretability.core.schemas import PROTOCOL_VERSION

    PROBES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    collect(EXCHANGE, PROBES, valid_probes)
    runners: dict[str, object] = {}
    for row in load_sample():
        answer, out = PROBES / f"{row['id']}.probes.json", RESULTS / f"{row['id']}.json"
        if out.exists() or not answer.exists():
            continue
        record = load_record(row)
        sub = record.submission
        model = sub.identifier.model_name
        if model not in runners:
            runners[model] = _load_runner(model, "auto", "float32")
        probes = {
            ORIGINAL: (probes_from_verdict(record.verdict), record.verdict.reviewer_agent_model),
            REREVIEW: (ProbeSet.model_validate_json(answer.read_text()).probes, row["rereviewer"]),
        }
        result = {"id": row["id"], "protocol": PROTOCOL_VERSION}
        for arm, (arm_probes, reviewer) in probes.items():
            result[arm] = review_probes(sub, runners[model], arm_probes, reviewer)
        out.write_text(json.dumps(result, indent=1) + "\n")
        click.echo(f"{row['id']} {sub.identifier}: {result[ORIGINAL]['outcome']} → "
                   f"{result[REREVIEW]['outcome']}")  # fmt: skip


# --- report -------------------------------------------------------------------------


def load_rows() -> list[dict]:
    """The sample's rows that have a result, each with its result."""
    rows = []
    for row in load_sample():
        path = RESULTS / f"{row['id']}.json"
        if path.exists():
            rows.append(row | json.loads(path.read_text()))
    return rows


def held(row: dict, arm: str = REREVIEW) -> bool:
    """Whether ``arm``'s probes, measured now, give the record VERIFIED.

    Args:
        row: A measured row.
        arm: ``ORIGINAL`` for the record's own probes, ``REREVIEW`` for the new ones.
    """
    return row[arm]["outcome"] == "VERIFIED"


def hold_table(rows: list[dict], key: str, title: str) -> str:
    """The hold rates of ``rows`` split by ``key``, with their Wilson intervals.

    Args:
        rows: The rows of :func:`load_rows`.
        key: The row field that splits them: ``group`` or ``contributor``.
        title: The first column's heading.

    Returns:
        The Markdown table, with a total row.
    """
    from null_calibration import wilson

    lines = [
        f"| {title} | Records | Own probes still VERIFIED | New probes VERIFIED (holds) "
        "| Mean balanced accuracy, own → new |",
        "| --- | --- | --- | --- | --- |",
    ]
    splits = sorted({r[key] for r in rows})
    for name in [*splits, None]:
        part = [r for r in rows if name in (None, r[key])]
        if not part:
            continue
        own = sum(held(r, ORIGINAL) for r in part)
        new = sum(held(r) for r in part)
        ba_own = sum(r[ORIGINAL]["balanced_accuracy"] for r in part) / len(part)
        ba_new = sum(r[REREVIEW]["balanced_accuracy"] for r in part) / len(part)
        label = f"`{name}`" if name else "**All**"
        lines.append(f"| {label} | {len(part)} | {wilson(own, len(part))} "
                     f"| {wilson(new, len(part))} | {ba_own:.3f} → {ba_new:.3f} |")  # fmt: skip
    return "\n".join(lines)


def gate_table(rows: list[dict]) -> str:
    """How many records fail each gate, with their own probes and with the new ones.

    Args:
        rows: The measured rows.
    """
    gates = sorted({g for r in rows for arm in (ORIGINAL, REREVIEW) for g in r[arm]["gates"]})
    lines = ["| Gate failed | Own probes | New probes |", "| --- | --- | --- |"]
    for gate in gates:
        cells = [sum(not r[arm]["gates"].get(gate, True) for r in rows)
                 for arm in (ORIGINAL, REREVIEW)]  # fmt: skip
        lines.append(f"| `{gate}` | {cells[0]} | {cells[1]} |")
    return "\n".join(lines)


@cli.command()
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def report(out):
    """Write one row per measured record to ``--out`` and print the tables.

    Args:
        out: The JSONL file of the rows.
    """
    rows = load_rows()
    if not rows:
        raise click.ClickException("no record is measured yet")
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    click.echo(hold_table(rows, "contributor", "Contributor") + "\n")
    click.echo(hold_table(rows, "group", "Original reviewer") + "\n")
    click.echo(gate_table(rows))


if __name__ == "__main__":
    cli()
