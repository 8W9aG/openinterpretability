"""Join trajectories to their draws and records, and find where they stray from the skill.

Part 2 of #3258. A land-experiment driver runs ``open-interpretability next``, which prints
``Next experiment: <kind> on <slug>`` and the draw's steps, each command after a ``$``. An
``explain --run`` session gets ``The draw is fixed: a <kind> draw on <slug>`` and the steps
in its prompt (:mod:`openinterpretability.loops.loop_sessions`). :func:`join` reads that text. It
gives each subagent the draw of its driver, and finds the record that the driver wrote.

A stray is a place where a transcript departs from its skill:

- ``skipped step: <key>``: no ``Bash`` call ran a command of the draw's steps.
- ``full read: ev.json``: a ``Read`` of the evidence with no limit and no offset.
- ``skill re-read: <name>``: a ``Read`` of a skill's ``SKILL.md``. The ``Skill`` tool
  loaded that skill before, or an earlier call read the same file.

The join gives the record's path, not its verdict. The mining looks at process failures,
not at verdicts: instructions tuned towards verified results invite Goodhart's law.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from openinterpretability.core.paths import experiments_dir
from openinterpretability.sessions.trajectories import SEPARATORS, Trajectory, command_key

# The draw's kind and unit, in `next`'s output or in an `explain --run` prompt. A slug can
# hold a ".", so the unit ends at the last "." before a space or the end of the text.
DRAWS = (
    re.compile(r"Next experiment: ([a-z_]+) on (\S+?)\.?(?=\s|$)"),
    re.compile(r"draw is fixed: an? ([a-z_]+) draw on (\S+?)\.?(?=\s|$)"),
)
STEP = re.compile(r"^\s*\$ (.+)$", re.MULTILINE)  # a command of a step (draw_steps.render)
STEPS = "\nSteps:"  # in `next --steps`, the steps come after this line
UV_RUN = re.compile(r"^\s*uv run\s+")  # a step's command is run with or without it
STAMP = "%Y%m%dT%H%M%SZ"  # a record's file name (wiki/experiments/<slug>/<stamp>.json)
EVIDENCE = "ev.json"  # the scan evidence, which the skills say not to read in full
SKILL = "SKILL.md"


def draw_of(text: str) -> tuple[str, str, list[str]]:
    """The draw that ``text`` names: its kind, its unit and its steps' commands.

    Args:
        text: ``next``'s output, or an ``explain --run`` prompt.

    Returns:
        The kind, the unit's slug and the commands. ("", "", []) when the text names no
        draw. In ``next``'s output, only the commands after ``Steps:`` count.

    Examples:
        >>> draw_of("Next experiment: revise on m/L1/N2-positive\\n  $ a x\\nSteps:\\n  $ b y")
        ('revise', 'm/L1/N2-positive', ['b y'])
        >>> draw_of("The draw is fixed: an explore draw on q/L1.5/N2-negative. Run:\\n $ c")
        ('explore', 'q/L1.5/N2-negative', ['c'])
        >>> draw_of("Next experiment: {c.kind}")
        ('', '', [])
    """
    for pattern in DRAWS:
        found = pattern.search(text)
        if found:
            steps = text.split(STEPS, 1)[-1]
            return found.group(1), found.group(2), [c.strip() for c in STEP.findall(steps)]
    return "", "", []


def _keys(command: str) -> list[str]:
    """The key of each command in a shell line, without ``uv run``.

    Args:
        command: A ``Bash`` call's command on one line (``call_argument``), or a step's.

    Returns:
        One :func:`~openinterpretability.sessions.trajectories.command_key` per command that has
        words.

    Examples:
        >>> _keys("cd x && uv run open-interpretability audit --m a; git add f &")
        ['open-interpretability audit', 'git add f &']
    """
    keys = (command_key(UV_RUN.sub("", part)) for part in SEPARATORS.split(command))
    return [k for k in keys if k]


def _ran(step: str, ran: list[str]) -> bool:
    """Whether a call ran a step's command: a key that is the step's, or starts with it.

    Args:
        step: The step's key.
        ran: The keys of the transcript's ``Bash`` calls.

    Returns:
        True when one of them matches.

    Examples:
        >>> _ran("git add f", ["git add f &"]), _ran("git add", ["git adder"])
        (True, False)
    """
    return any(k == step or k.startswith(step + " ") for k in ran)


def strays(trajectory: Trajectory, commands: list[str]) -> list[str]:
    """Where ``trajectory`` strays from its skill.

    Args:
        trajectory: A trajectory.
        commands: Its draw's steps' commands, or [] for a subagent or no draw.

    Returns:
        One label per stray, in the order of the calls, then the skipped steps.

    Examples:
        >>> from openinterpretability.sessions.trajectories import Step
        >>> calls = [Step("Skill", "land", False, False, None, 0, 0.0),
        ...          Step("Read", ".claude/skills/land/SKILL.md", False, False, None, 0, 0.0),
        ...          Step("Read", "runs/u/ev.json", False, False, None, 0, 0.0),
        ...          Step("Bash", "make lint", False, False, None, 0, 0.0)]
        >>> strays(Trajectory("s", False, calls), ["make lint", "make test -q"])
        ['skill re-read: land', 'full read: ev.json', 'skipped step: make test']
    """
    found: list[str] = []
    loaded: set[str] = set()
    read: set[str] = set()
    for step in trajectory.steps:
        path = PurePosixPath(step.argument)
        if step.tool == "Skill":
            loaded.add(step.argument)
        elif step.tool == "Read" and path.name == EVIDENCE and not step.bounded:
            found.append(f"full read: {EVIDENCE}")
        elif step.tool == "Read" and path.name == SKILL:
            if path.parent.name in loaded or step.argument in read:
                found.append(f"skill re-read: {path.parent.name}")
            read.add(step.argument)
    ran = [k for s in trajectory.steps if s.tool == "Bash" for k in _keys(s.argument)]
    skipped = {k: None for c in commands for k in _keys(c) if not _ran(k, ran)}
    return found + [f"skipped step: {k}" for k in skipped]


def record(wiki: Path, unit: str, start: datetime | None, end: datetime | None) -> str:
    """The newest record of ``unit`` that was written between ``start`` and ``end``.

    Args:
        wiki: The wiki folder, which holds ``experiments/<slug>/<stamp>.json``.
        unit: The unit's slug.
        start: The session's first time.
        end: The session's last time.

    Returns:
        The record's path under ``experiments/``, or "" when there is none.

    Examples:
        >>> wiki = Path(getfixture("tmp_path"))
        >>> folder = experiments_dir(wiki) / "m" / "L1"
        >>> folder.mkdir(parents=True)
        >>> for name in ("20261201T100000Z.json", "20261201T110000Z.json", "x.json"):
        ...     _ = (folder / name).write_text("{}")
        >>> at = datetime(2026, 12, 1, 9, tzinfo=UTC)
        >>> record(wiki, "m/L1", at, at.replace(hour=10, minute=30))
        'm/L1/20261201T100000Z.json'
        >>> record(wiki, "m/L1", None, None), record(wiki, "", at, at)
        ('', '')
    """
    if not unit or start is None or end is None:
        return ""
    found = []
    for path in (experiments_dir(wiki) / unit).glob("*.json"):
        try:
            at = datetime.strptime(path.stem, STAMP).replace(tzinfo=UTC)
        except ValueError:
            continue
        if start <= at <= end:
            found.append(path.name)
    return f"{unit}/{max(found)}" if found else ""


def join(trajectories: list[Trajectory], wiki: Path) -> None:
    """Set each trajectory's draw, unit, record and strays.

    A driver reads its own draw. A subagent takes its driver's draw and record, when the
    driver is in ``trajectories``.

    Args:
        trajectories: The trajectories, which this changes.
        wiki: The wiki folder, for :func:`record`.

    Examples:
        >>> driver = Trajectory("s", False, session="s", draw_text="Next experiment: explore on u")
        >>> helper = Trajectory("agent-a", True, session="s")
        >>> join([helper, driver], Path(getfixture("tmp_path")))
        >>> helper.draw, helper.unit, driver.record
        ('explore', 'u', '')
    """
    drivers = {t.session: t for t in trajectories if not t.subagent}
    for t in drivers.values():
        t.draw, t.unit, commands = draw_of(t.draw_text)
        t.record = record(wiki, t.unit, t.start, t.end)
        t.strays = strays(t, commands)
    for t in trajectories:
        if t.subagent:
            driver = drivers.get(t.session)
            if driver is not None:
                t.draw, t.unit, t.record = driver.draw, driver.unit, driver.record
            t.strays = strays(t, [])


def mine_joins(trajectories: list[Trajectory], top: int = 10) -> dict[str, Any]:
    """Add the joined trajectories up by draw kind, and count their strays.

    Args:
        trajectories: Trajectories after :func:`join`.
        top: The most rows of the strays table.

    Returns:
        Aggregates only:

        - ``draws``: per draw kind ("" for none), the transcripts, calls, failures,
          retries and tokens.
        - ``strays``: the strays that the most transcripts have, with their count.

    Examples:
        >>> mine_joins([Trajectory("s", False, draw="explore", strays=["a", "a"], tokens=9)])
        ... # doctest: +NORMALIZE_WHITESPACE
        {'draws': [{'draw': 'explore', 'transcripts': 1, 'calls': 0, 'failed': 0,
          'retries': 0, 'tokens': 9}], 'strays': [{'stray': 'a', 'transcripts': 1, 'count': 2}]}
    """
    draws: dict[str, Counter] = defaultdict(Counter)
    for t in trajectories:
        draws[t.draw].update(
            transcripts=1, calls=len(t.steps), failed=sum(s.failed for s in t.steps),
            retries=sum(s.retry for s in t.steps), tokens=t.tokens,
        )  # fmt: skip
    fields = ("transcripts", "calls", "failed", "retries", "tokens")
    count = Counter(s for t in trajectories for s in t.strays)
    spread = Counter(s for t in trajectories for s in set(t.strays))
    return {
        "draws": [
            {"draw": k} | {f: draws[k][f] for f in fields}
            for k in sorted(draws, key=lambda k: (-draws[k]["tokens"], k))
        ],
        "strays": [
            {"stray": s, "transcripts": spread[s], "count": count[s]}
            for s in sorted(spread, key=lambda s: (-spread[s], -count[s], s))[:top]
        ],
    }


def join_report(mined: dict[str, Any]) -> list[str]:
    """The lines that print the result of :func:`mine_joins`.

    Args:
        mined: The result of :func:`mine_joins`.

    Returns:
        One table for the draw kinds, and one for the strays.

    Examples:
        >>> join_report({"draws": [{"draw": "", "transcripts": 1, "calls": 2, "failed": 0,
        ...     "retries": 0, "tokens": 1234}], "strays": []})[2]
        '  1 2 0 0 1,234  (no draw)'
    """
    lines = ["", "By draw kind (transcripts, calls, failed, retries, tokens):"]
    lines += [
        f"  {d['transcripts']} {d['calls']} {d['failed']} {d['retries']} {d['tokens']:,}  "
        f"{d['draw'] or '(no draw)'}"
        for d in mined["draws"]
    ]
    lines += ["", "Strays from the skill (transcripts, count):"]
    lines += [f"  {s['transcripts']} {s['count']}  {s['stray']}" for s in mined["strays"]]
    return lines
