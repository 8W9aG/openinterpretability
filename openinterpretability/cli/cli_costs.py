"""``open-interpretability costs`` and ``open-interpretability usage``: what experiments cost.

``open-interpretability costs`` summarises costs from ledgers of commands or from the registry's
records. ``open-interpretability usage`` records what an external answerer used.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import click

from openinterpretability.cli import cli
from openinterpretability.core.paths import experiments_dir


def read_ledger(paths) -> list[dict]:
    """Return every entry from the ledgers at ``paths``.

    Missing ledger files count as empty.

    Args:
        paths: Ledger file paths to read.

    Returns:
        The entries, in the order of ``paths`` and of each file's lines.

    Examples:
        >>> tmp = getfixture("tmp_path")
        >>> _ = (tmp / "costs.jsonl").write_text('{"command": "audit", "seconds": 1.5}\\n')
        >>> read_ledger([tmp / "missing.jsonl", tmp / "costs.jsonl"])
        [{'command': 'audit', 'seconds': 1.5}]
    """
    entries = []
    for path in paths:
        if not path.exists():
            continue  # an iteration that ran no openinterpretability command
        for line in path.read_text().splitlines():
            if line.strip():
                entries.append(json.loads(line))
    return entries


def read_session(path: Path) -> dict | None:
    """The result object of ``claude -p --output-format json``, or ``None``.

    Args:
        path: Path to the session JSON file.

    Returns:
        The object, or ``None`` if the file can't be read or holds no JSON object.

    Examples:
        >>> tmp = getfixture("tmp_path")
        >>> _ = (tmp / "session.json").write_text('{"num_turns": 3}')
        >>> read_session(tmp / "session.json")
        {'num_turns': 3}
        >>> read_session(tmp / "missing.json") is None
        True
    """
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def reported_usd(entries: list[dict], sessions: list[dict]) -> tuple[float, int]:
    """Dollars reported by the LLM calls and driving sessions, and the count left unpriced.

    Args:
        entries: Ledger entry dicts from ``read_ledger``.
        sessions: Session result dicts from ``read_session``.

    Returns:
        The total in dollars, and how many calls and sessions have no cost.

    Examples:
        >>> calls = [{"cost_usd": 0.25}, {"cost_usd": None}]
        >>> reported_usd([{"llm_calls": calls}], [{"total_cost_usd": 1.5}])
        (1.75, 1)
    """
    calls = [c for e in entries for c in e.get("llm_calls", [])]
    priced = [c["cost_usd"] for c in calls if c.get("cost_usd") is not None]
    priced += [s["total_cost_usd"] for s in sessions if s.get("total_cost_usd") is not None]
    unpriced = sum(c.get("cost_usd") is None for c in calls)
    unpriced += sum(
        s.get("total_cost_usd") is None and "ledger_cost_usd" not in s for s in sessions
    )
    return sum(priced), unpriced


def summarise(entries: list[dict], sessions: list[dict]) -> str:
    """Tables of wall time per command and stage, and of LLM usage, from ledgers and sessions.

    Args:
        entries: Ledger entry dicts to summarise.
        sessions: Session result dicts from the driving agent.

    Returns:
        The tables and a last line with the totals, as one text.

    Examples:
        >>> print(summarise([{"command": "audit", "seconds": 90.0}], [{"total_cost_usd": 1.5}]))
        Commands (wall time, s):
          audit                  ×1        90.0
        Driver: 1 session, 0.0 min, 0 turns, 0 input (0 cache reads) + 0 output tokens, $1.50
        Total: 1.5 min in openinterpretability commands, $1.50 reported
    """
    commands: dict[str, list[float]] = defaultdict(list)
    stages: dict[str, list[float]] = defaultdict(list)
    for e in entries:
        commands[e["command"]].append(e["seconds"])
        for s in e.get("stages", []):
            stages[s["stage"]].append(s["seconds"])
    lines = _table("Commands", commands) + _table("Stages", stages)
    calls: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for e in entries:
        for c in e.get("llm_calls", []):
            calls[(c["agent"], c["model"])].append(c)
    if calls:
        lines.append("LLM calls:")
        for (agent, model), cs in sorted(calls.items()):
            lines.append(f"  {agent:<9} {model:<34} ×{len(cs):<3} {_usage(cs)}")
    if sessions:
        lines.append(f"Driver: {_session(sessions)}")
    total = sum(e["seconds"] for e in entries)
    known = [c["cost_usd"] for cs in calls.values() for c in cs if c.get("cost_usd") is not None]
    known += [s["total_cost_usd"] for s in sessions if s.get("total_cost_usd") is not None]
    cost = f", ${sum(known):.2f} reported" if known else ""
    took = f"{total / 60:.1f} min" if total >= 60 else f"{total:.1f} s"
    lines.append(f"Total: {took} in openinterpretability commands{cost}")
    return "\n".join(lines)


def _table(title: str, groups: dict[str, list[float]]) -> list[str]:
    """Format a wall-time summary table for ``groups`` under ``title``.

    Args:
        title: Heading for the table section.
        groups: Mapping from item names to lists of elapsed seconds.
    """
    rows = sorted(groups.items(), key=lambda kv: -sum(kv[1]))
    head = [f"{title} (wall time, s):"] if rows else []
    return head + [f"  {name:<22} ×{len(secs):<3} {sum(secs):9.1f}" for name, secs in rows]


def _usage(calls: list[dict]) -> str:
    """Format token counts, prompt size, and cost across ``calls``.

    Args:
        calls: LLM call dicts for one agent and model pair.
    """

    def total(key):
        """Sum non-null ``key`` values across ``calls``, or return ``None``.

        Args:
            key: Field name to sum from each call dict.
        """
        # Return None when every call omits the field so missing data does not show as zero.
        values = [c[key] for c in calls if c.get(key) is not None]
        return sum(values) if values else None

    parts = []
    if (chars := total("prompt_chars")) is not None:
        parts.append(f"{chars / 1000:.0f}k prompt chars")
    prompt, completion = total("prompt_tokens"), total("completion_tokens")
    if prompt is not None or completion is not None:
        cached = total("cached_tokens")
        hit = f" ({cached:,} cached)" if cached else ""
        parts.append(f"{prompt or 0:,}{hit} + {completion or 0:,} tokens")
    if (cost := total("cost_usd")) is not None:
        parts.append(f"${cost:.3f}")
    if any(c.get("external") and c.get("prompt_tokens") is None for c in calls):
        parts.append("external without a usage file: no token counts")
    return ", ".join(parts)


def _session(sessions: list[dict]) -> str:
    """Format aggregate duration, turns, tokens, and cost for ``sessions``.

    Args:
        sessions: Session result dicts from the driving agent.
    """
    usage: dict[str, int] = defaultdict(int)
    for s in sessions:
        for key, value in (s.get("usage") or {}).items():
            if isinstance(value, int):
                usage[key] += value
    minutes = sum(s.get("duration_ms") or 0 for s in sessions) / 60000
    turns = sum(s.get("num_turns") or 0 for s in sessions)
    read, written = usage["cache_read_input_tokens"], usage["cache_creation_input_tokens"]
    tokens = (
        f"{usage['input_tokens'] + read + written:,} input ({read:,} cache reads) + "
        f"{usage['output_tokens']:,} output tokens"
    )
    costs = [s["total_cost_usd"] for s in sessions if s.get("total_cost_usd") is not None]
    cost = f", ${sum(costs):.2f}" if costs else ""
    n = len(sessions)
    # A session driven by another provider names it (openinterpretability/sessions/providers.py,
    # #3245).
    drivers = sorted({f"{d['provider']}/{d['model']}" for s in sessions if (d := s.get("driver"))})
    by = f", driven by {', '.join(drivers)}" if drivers else ""
    return f"{n} session{'s' * (n != 1)}, {minutes:.1f} min, {turns} turns, {tokens}{cost}{by}"


def registry_costs(wiki_dir: Path) -> str:
    """Cost per experiment by role and model, over the records in ``wiki_dir``.

    Args:
        wiki_dir: Registry wiki directory holding experiment records.

    Returns:
        The table, or one line when no record holds an LLM call.

    Examples:
        >>> registry_costs(getfixture("tmp_path"))
        'No LLM calls recorded in 0 records.'
    """
    from openinterpretability.builder.compiler import load_records
    from openinterpretability.core.costs import by_agent

    records = load_records(experiments_dir(wiki_dir))
    rows = by_agent(
        (
            r.verdict.status if r.verdict else None,
            r.submission.provenance and r.submission.provenance.costs,
        )
        for r in records
    )
    if not rows:
        return f"No LLM calls recorded in {len(records)} records."

    def usd(v):
        """Format a dollar amount ``v``, or return a dash when ``None``.

        Args:
            v: Dollar amount, or ``None`` when unpriced.
        """
        return f"${v:.3f}" if v is not None else "–"

    lines = [
        f"LLM cost per experiment ({len(records)} records; priced = every call has a cost):",
        f"  {'role':<9} {'model':<40} {'priced':>11} {'mean':>8} {'per VERIFIED':>13}",
    ]
    for r in rows:
        priced = f"{r['priced']}/{r['experiments']}"
        lines.append(
            f"  {r['agent']:<9} {r['model']:<40} {priced:>11} {usd(r['mean_usd']):>8} "
            f"{usd(r['usd_per_verified']):>13}"
        )
    return "\n".join(lines)


@cli.command()
@click.argument("ledgers", nargs=-1, type=click.Path(dir_okay=False, path_type=Path))
@click.option(
    "--session",
    "sessions",
    multiple=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="`claude -p --output-format json` output of the driving session (repeatable).",
)
@click.option(
    "--wiki-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Summarise the registry's records instead: LLM cost per experiment by role and "
    "model, mean and per VERIFIED result.",
)
@click.option(
    "--usd",
    is_flag=True,
    help="Print only the dollars reported, as one number. The count of unpriced calls "
    "goes to stderr. scripts/experiment-loop.sh compares it with its budgets.",
)
def costs(ledgers, sessions, wiki_dir, usd):
    """Summarise wall time and LLM usage, from ledgers or from the registry.

    The ledgers are $OPENINTERPRETABILITY_COSTS_LOG files. With --wiki-dir, it gives the registry's
    LLM costs by role and model.

    Set OPENINTERPRETABILITY_COSTS_LOG=<file> and every openinterpretability command appends what it
    measured there: its wall time, its stages and its LLM calls. Records hold the same numbers for
    their own experiment, in `submission.provenance.costs`. Reported, never gated.

    \f
    Args:
        ledgers: Ledger file paths to read.
        sessions: Session JSON files from the driving agent.
        wiki_dir: Registry wiki directory to summarise instead of ledgers.
        usd: Print only total reported dollars to stdout.

    Raises:
        click.UsageError: There is nothing to summarise, or ``wiki_dir`` comes with ledgers.

    Examples:
        >>> from click.testing import CliRunner
        >>> CliRunner().invoke(costs, ["--usd"]).output.strip()  # no ledger yet: nothing spent
        '0.0000'
    """
    if wiki_dir is not None:
        if ledgers or sessions:
            raise click.UsageError("--wiki-dir summarises records; drop the ledgers.")
        click.echo(registry_costs(wiki_dir))
        return
    if not ledgers and not sessions:
        if usd:  # no experiment has run yet, so nothing is spent
            click.echo("0.0000")
            return
        raise click.UsageError("Pass at least one ledger, --session file or --wiki-dir.")
    found = [s for s in (read_session(p) for p in sessions) if s is not None]
    if usd:
        dollars, unpriced = reported_usd(read_ledger(ledgers), found)
        if unpriced:
            click.echo(f"{unpriced} unpriced calls or sessions are not counted", err=True)
        click.echo(f"{dollars:.4f}")
        return
    click.echo(summarise(read_ledger(ledgers), found))


@cli.command()
@click.argument("agent")
@click.option(
    "--answer",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="The answer the subagent wrote, e.g. exchange/ev.hypothesis.json.",
)
def usage(agent, answer):
    """Record a Claude Code subagent's token usage next to the answer it wrote.

    AGENT is the agent ID that Claude Code reports when the subagent finishes. It can also
    be the path of the subagent's transcript:
    ~/.claude/projects/<project>/<session>/subagents/agent-<id>.jsonl.
    Writes <answer>.usage.json. `audit --hypothesis`, `review --probes` and
    `score --task` read it to record the call's tokens and cost. They price it at list
    price for the model that they record. That is after $OPENINTERPRETABILITY_MODEL_ALIASES, so a
    proxied model is priced as the model that actually answered.

    \f
    Args:
        agent: Subagent ID or path to its JSONL transcript.
        answer: Answer file written by the subagent.

    Raises:
        click.BadParameter: ``agent`` has no transcript.

    Examples:
        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> use = {"input_tokens": 10, "output_tokens": 5}
        >>> row = {"type": "assistant", "message": {"id": "r1", "model": "m", "usage": use}}
        >>> _ = (tmp / "agent-1.jsonl").write_text(json.dumps(row))
        >>> _ = (tmp / "ev.hypothesis.json").write_text("{}")
        >>> args = [str(tmp / "agent-1.jsonl"), "--answer", str(tmp / "ev.hypothesis.json")]
        >>> CliRunner().invoke(usage, args).output.strip()
        'm: 1 requests, 10 input (0 cache reads) + 5 output tokens. Wrote ...usage.json'
    """
    from openinterpretability.core.records.transcripts import find_transcript

    try:
        transcript = find_transcript(agent)
    except FileNotFoundError as exc:
        raise click.BadParameter(str(exc), param_hint="AGENT") from exc
    write_usage(transcript, answer)


def _prior_forbidden_reads(usage_file: Path) -> list[str]:
    """Read previously recorded ``forbidden_reads`` from ``usage_file``, if any.

    Args:
        usage_file: Existing ``<answer>.usage.json`` path.

    Returns:
        Previously recorded blocked paths, or an empty list.
    """
    import json

    if not usage_file.is_file():
        return []
    try:
        loaded = json.loads(usage_file.read_text()).get("forbidden_reads")
    except (OSError, ValueError, AttributeError):
        return []
    return [p for p in loaded if isinstance(p, str)] if isinstance(loaded, list) else []


def write_usage(
    transcript: Path,
    answer: Path,
    *,
    extra_transcripts: tuple[Path, ...] | list[Path] = (),
) -> None:
    """Write ``<answer>.usage.json`` from a subagent's transcript, and say what it holds.

    For a reviewer's answer it also records blocked paths read across every provided
    transcript. Earlier recorded reads are kept, so ``review --probes`` can refuse the
    probes. ``usage`` and ``ask`` both call it.

    Args:
        transcript: The subagent's transcript.
        answer: The answer file that the subagent wrote.
        extra_transcripts: Earlier subagent transcripts from the same session to audit too.

    Examples:
        >>> tmp = getfixture("tmp_path")
        >>> use = {"input_tokens": 10, "output_tokens": 5}
        >>> row = {"type": "assistant", "message": {"id": "r1", "model": "m", "usage": use}}
        >>> _ = (tmp / "agent-1.jsonl").write_text(json.dumps(row))
        >>> _ = (tmp / "ev.hypothesis.json").write_text("{}")
        >>> write_usage(tmp / "agent-1.jsonl", tmp / "ev.hypothesis.json")
        m: 1 requests, 10 input (0 cache reads) + 5 output tokens. Wrote ...usage.json
    """
    from openinterpretability.core.costs import usage_path
    from openinterpretability.core.paths import PROBES_SUFFIX
    from openinterpretability.core.records.transcripts import forbidden_reads, usage_from_transcript

    found = usage_from_transcript(transcript)
    out = usage_path(answer)
    if answer.name.endswith(PROBES_SUFFIX):  # a reviewer's answer: check its isolation
        read: list[str] = _prior_forbidden_reads(out)
        tried: list[str] = []
        for path in (*extra_transcripts, transcript):
            r, t = forbidden_reads(path)
            for item in r:
                if item not in read:
                    read.append(item)
            for item in t:
                if item not in tried:
                    tried.append(item)
        found = found.model_copy(update={"forbidden_reads": read})
        if tried:
            click.echo(f"The reviewer tried to read blocked paths: {', '.join(tried)}", err=True)
        if found.forbidden_reads:
            click.echo(
                "warning: the reviewer read blocked paths, so `review --probes` will refuse "
                f"{answer}: {', '.join(found.forbidden_reads)}. Run a new reviewer.",
                err=True,
            )
    out.write_text(found.model_dump_json(indent=2) + "\n")
    tokens = found.input_tokens + found.cache_read_tokens
    tokens += found.cache_write_5m_tokens + found.cache_write_1h_tokens
    click.echo(
        f"{found.model}: {found.requests} requests, {tokens:,} input "
        f"({found.cache_read_tokens:,} cache reads) + {found.output_tokens:,} output tokens. "
        f"Wrote {out}"
    )
