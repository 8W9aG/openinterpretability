"""Trajectories of Claude Code sessions: each tool call, its result and its cost (#3258).

A trajectory is the list of tool calls in one Claude Code transcript. The transcript is a
driver's session (``~/.claude/projects/<project>/<session>.jsonl``) or a subagent's
(``.../<session>/subagents/agent-<id>.jsonl``). :func:`mine` adds trajectories up. It finds
failed commands, retries, files that many sessions read, and the costliest tools.

Transcripts hold local paths, usernames and possibly secrets. So every text that this
module returns is redacted first (:func:`redact`). Nothing is collected unless a user runs
``open-interpretability trajectories``, and that command never writes a raw transcript.

The API reports token usage per request, not per tool call. A request can make more than
one call, so each call gets an equal part of its request's tokens. This is an estimate.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openinterpretability.sessions.claude_sessions import call_argument

# A token or key in a command or a path. The first group is a known token prefix. The second
# group is the name of an environment variable whose value is secret.
SECRET = re.compile(
    r"\b(ghp_|gho_|ghs_|github_pat_|sk-|lin_api_|hf_)[A-Za-z0-9_\-]{8,}"
    r"|\b([A-Z][A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD))=\S+"
)
ENVIRONMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=\S*")  # a variable set before a command
SEPARATORS = re.compile(r"&&|\|\||;|\|")  # between the commands of one shell line
COMMAND_WORDS = 4  # the most words of a command that its key keeps
NEXT = "open-interpretability next"  # the command that draws an experiment and prints it
FIXED = "draw is fixed: "  # in the prompt of an ``explain --run`` session (loop_sessions)
USAGE = (
    "input_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "output_tokens",
)


EXCHANGE_UNIT = re.compile(r"(?:^|(?<=/))exchange/[^/]+/")  # a unit's folder in exchange/


def redact(text: str, cwd: str = "", home: str = "") -> str:
    """``text`` with no local paths and no secrets.

    Args:
        text: A command, a path or other text from a transcript.
        cwd: The session's working directory. Paths in it become relative.
        home: The home directory, which becomes ``~``. So does its form in a Claude Code
            project folder's name, with ``-`` for ``/`` (``-home-u-repo``).

    Returns:
        The redacted text.

    Examples:
        >>> redact("cat /home/u/repo/a.md /home/u/b", "/home/u/repo", "/home/u")
        'cat a.md ~/b'
        >>> redact("~/.claude/projects/-home-u-repo/memory/a.md", "", "/home/u")
        '~/.claude/projects/~-repo/memory/a.md'
        >>> redact("GH_TOKEN=abc gh pr list && echo ghp_0123456789abc")
        'GH_TOKEN=*** gh pr list && echo ghp_***'
    """
    cwd = cwd.rstrip("/")
    if cwd:
        text = text.replace(cwd + "/", "").replace(cwd, ".")
    if home := home.rstrip("/"):
        text = text.replace(home, "~").replace(home.replace("/", "-"), "~")
    return SECRET.sub(lambda m: f"{m.group(2)}=***" if m.group(2) else f"{m.group(1)}***", text)


def command_key(command: str) -> str:
    """The first words of a shell command, which group its calls for :func:`mine`.

    The key skips variables set before the command and ``cd`` commands. It stops at an
    option, a quoted word, a redirection or a variable, and after :data:`COMMAND_WORDS`.

    Args:
        command: The command line of a ``Bash`` call.

    Returns:
        The key, or "" when the command has no words.

    Examples:
        >>> command_key("cd repo && X=1 uv run open-interpretability audit --hypothesis h")
        'uv run open-interpretability audit'
        >>> command_key("gh pr checks 12 --watch")
        'gh pr checks 12'
        >>> command_key("cd repo")
        ''
    """
    first = command.strip().split("\n", 1)[0]  # pragma: no mutate, equivalent: same [0]
    for part in SEPARATORS.split(first):
        words = part.split()
        while words and ENVIRONMENT.fullmatch(words[0]):
            words.pop(0)
        if not words or words[0] == "cd":
            continue
        key: list[str] = []
        for word in words:
            if word.startswith(("-", "'", '"', "$", "<", ">")) or len(key) == COMMAND_WORDS:
                break
            key.append(word)
        return " ".join(key)
    return ""


@dataclass(frozen=True)
class Step:
    """One tool call of a trajectory, and its result."""

    tool: str
    argument: str  # the call's main argument, redacted (claude_sessions.ARGUMENTS)
    failed: bool  # its result is an error
    retry: bool  # an earlier call with the same tool and argument failed
    seconds: float | None  # from the call to its result; None when one time is missing
    chars: int  # the characters of its result, which the context then holds
    tokens: float  # its equal part of the tokens of the request that made it
    bounded: bool = False  # it set a limit or an offset, so it read only part of a file

    @property
    def key(self) -> str:
        """The group of the call: a ``Bash`` call's :func:`command_key`, else the tool.

        Returns:
            The group.

        Examples:
            >>> Step("Bash", "make test -q", False, False, None, 0, 0.0).key
            'make test'
            >>> Step("Read", "a.md", False, False, None, 0, 0.0).key
            'Read'
        """
        return command_key(self.argument) if self.tool == "Bash" else self.tool


@dataclass
class Trajectory:
    """The tool calls of one transcript, and its totals."""

    name: str  # the transcript's file name without ".jsonl"
    subagent: bool  # a subagent's transcript, not a driver's
    steps: list[Step] = field(default_factory=list)
    requests: int = 0  # API requests
    tokens: int = 0  # input, cache and output tokens of every request
    seconds: float = 0.0  # from the first to the last timestamp
    session: str = ""  # the driver's session id: a subagent's is its folder's
    start: datetime | None = None  # the first timestamp
    end: datetime | None = None  # the last timestamp
    draw_text: str = ""  # redacted text that names the draw: a prompt or `next`'s output
    draw: str = ""  # the draw's kind, for example "explore" (trajectory_joins.join)
    unit: str = ""  # the drawn unit's slug
    record: str = ""  # the record that the session wrote, under wiki/experiments/
    strays: list[str] = field(default_factory=list)  # where it strays from the skill

    def line(self) -> str:
        """One line that sums the trajectory up.

        Returns:
            The name, the role, the calls, failures, retries, requests, tokens and minutes.
            Then the draw, the record and the strays, when the trajectory has them.

        Examples:
            >>> Trajectory("s", True, requests=2, tokens=1234, seconds=90).line()
            's (subagent): 0 calls, 0 failed, 0 retries, 2 requests, 1,234 tokens, 1.5 min'
            >>> Trajectory("s", False, draw="explore", unit="m/L1/N2-positive",
            ...            record="m/L1/N2-positive/x.json", strays=["a"]).line().split("min, ")[1]
            'explore on m/L1/N2-positive, record m/L1/N2-positive/x.json, 1 strays'
        """
        failed = sum(s.failed for s in self.steps)
        retries = sum(s.retry for s in self.steps)
        role = "subagent" if self.subagent else "driver"
        return (
            f"{self.name} ({role}): {len(self.steps)} calls, {failed} failed, "
            f"{retries} retries, {self.requests} requests, {self.tokens:,} tokens, "
            f"{self.seconds / 60:.1f} min"
        ) + "".join(
            f", {part}"
            for part in (
                self.draw and f"{self.draw} on {self.unit}",
                self.record and f"record {self.record}",
                self.strays and f"{len(self.strays)} strays",
            )
            if part
        )


def _time(value: Any) -> datetime | None:
    """The time of a transcript line.

    Args:
        value: The line's ``timestamp``.

    Returns:
        The time, or None when there is none or it can't be read. A time with no zone is
        in UTC.
    """
    try:
        at = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return at if at.tzinfo else at.replace(tzinfo=UTC)


def _text(content: Any) -> str:
    """The text of a message's or a tool result's content.

    Args:
        content: The ``content``: a string, or a list of text blocks.

    Returns:
        The text, or "" for content of another type.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
    return ""


@dataclass
class _Read:
    """What :func:`_read` finds in a transcript, before the calls become steps."""

    usage: dict[str, int] = field(default_factory=dict)  # request id → tokens of its last line
    calls: list[tuple[str, str, Any, str, datetime | None]] = field(default_factory=list)
    # each call: its id, its request id, its input, its tool and its time
    results: dict[str, tuple[bool, int, datetime | None]] = field(default_factory=dict)
    # call id → whether its result is an error, the result's characters and its time
    times: list[datetime] = field(default_factory=list)
    cwd: str = ""
    draws: set[str] = field(default_factory=set)  # the ids of calls that ran NEXT
    draw_text: str = ""  # the first prompt with FIXED, or the first result of NEXT


def _read(path: Path) -> _Read:
    """Read the requests, calls, results and times of the transcript at ``path``.

    Args:
        path: A Claude Code transcript.

    Returns:
        What it holds. A line that is not a JSON object, for example one cut off by a
        crash, is skipped.
    """
    found = _Read()
    for line in path.read_text().splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        found.cwd = found.cwd or str(entry.get("cwd") or "")
        at = _time(entry.get("timestamp"))
        if at is not None:
            found.times.append(at)
        message = entry.get("message")
        if not isinstance(message, dict):
            continue
        request = str(message.get("id") or entry.get("uuid"))
        if entry.get("type") == "assistant" and isinstance(message.get("usage"), dict):
            found.usage[request] = sum(message["usage"].get(k) or 0 for k in USAGE)
        content = message.get("content")
        if entry.get("type") == "user" and FIXED in _text(content) and not found.draw_text:
            found.draw_text = _text(content)
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                found.calls.append((str(block.get("id")), request, block.get("input"),
                                    str(block.get("name")), at))  # fmt: skip
                if block.get("name") == "Bash" and NEXT in call_argument(block.get("input")):
                    found.draws.add(str(block.get("id")))
            elif block.get("type") == "tool_result":
                text = _text(block.get("content"))
                call = str(block.get("tool_use_id"))
                found.results[call] = (bool(block.get("is_error")), len(text), at)
                if call in found.draws and not found.draw_text:
                    found.draw_text = text
    return found


def trajectory(path: Path, home: str = "") -> Trajectory:
    """Read the trajectory of the transcript at ``path``.

    Args:
        path: A Claude Code transcript, one JSON object per line.
        home: The home directory, for :func:`redact`.

    Returns:
        Its trajectory. A line that is not JSON, for example one cut off by a crash, is
        skipped.

    Examples:
        >>> path = Path(getfixture("tmp_path")) / "s.jsonl"
        >>> use = {"type": "tool_use", "id": "c", "name": "Bash", "input": {"command": "ls"}}
        >>> done = {"type": "tool_result", "tool_use_id": "c", "content": "a b"}
        >>> _ = path.write_text(json.dumps({"type": "assistant", "message": {
        ...     "id": "r", "usage": {"input_tokens": 9}, "content": [use]}}) + "\\n"
        ...     + json.dumps({"type": "user", "message": {"content": [done]}}))
        >>> (step,) = trajectory(path).steps
        >>> step.tool, step.argument, step.failed, step.seconds, step.chars, step.tokens
        ('Bash', 'ls', False, None, 3, 9.0)
    """
    read = _read(path)
    per_request = Counter(request for _, request, _, _, _ in read.calls)
    subagent = path.parent.name == "subagents"
    start, end = (min(read.times), max(read.times)) if read.times else (None, None)
    found = Trajectory(
        name=path.stem,
        subagent=subagent,
        requests=len(read.usage),
        tokens=sum(read.usage.values()),
        seconds=(end - start).total_seconds() if start and end else 0.0,
        session=path.parent.parent.name if subagent else path.stem,
        start=start,
        end=end,
        draw_text=redact(read.draw_text, read.cwd, home),
    )
    failed_before: set[tuple[str, str]] = set()
    for call, request, arguments, tool, at in read.calls:
        failed, chars, done = read.results.get(call, (False, 0, None))
        argument = redact(call_argument(arguments), read.cwd, home)
        seconds = (done - at).total_seconds() if at and done else None
        found.steps.append(Step(
            tool=tool, argument=argument, failed=failed,
            retry=(tool, argument) in failed_before, seconds=seconds, chars=chars,
            tokens=read.usage.get(request, 0) / per_request[request],
            bounded=isinstance(arguments, dict) and bool({"limit", "offset"} & arguments.keys()),
        ))  # fmt: skip
        if failed:
            failed_before.add((tool, argument))
    return found


def transcript_files(paths: list[Path]) -> list[Path]:
    """The transcripts at ``paths``: files as they are, and every ``*.jsonl`` under folders.

    Args:
        paths: Transcripts, session folders or project folders.

    Returns:
        The files in order, without duplicates.

    Examples:
        >>> folder = Path(getfixture("tmp_path"))
        >>> (folder / "s").mkdir()
        >>> _ = (folder / "s" / "a.jsonl").write_text("")
        >>> [p.name for p in transcript_files([folder, folder / "s" / "a.jsonl"])]
        ['a.jsonl']
    """
    files: list[Path] = []
    for path in paths:
        files += sorted(path.rglob("*.jsonl")) if path.is_dir() else [path]
    return list(dict.fromkeys(files))


def mine(trajectories: list[Trajectory], top: int = 10) -> dict[str, Any]:
    """Add trajectories up, and find their friction.

    Args:
        trajectories: The trajectories.
        top: The most rows that each table keeps.

    Returns:
        Aggregates only, with no raw transcript text other than redacted command keys and
        file paths:

        - ``commands``: the call groups (:attr:`Step.key`) with the most failures.
        - ``files``: the files that the most transcripts read, with the reads and the
          characters that they added to the context.
        - ``tools``: each tool's calls, tokens and seconds, the most tokens first.

    Examples:
        >>> failed = Step("Bash", "make test", True, False, 2.0, 5, 10.0)
        >>> mined = mine([Trajectory("s", False, [failed], requests=1, tokens=10)])
        >>> mined["failed"], mined["commands"]
        (1, [{'key': 'make test', 'calls': 1, 'failed': 1, 'retries': 0}])
    """
    steps = [s for t in trajectories for s in t.steps]
    commands: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # calls, failed, retries
    tools: dict[str, list[float]] = defaultdict(lambda: [0, 0.0, 0.0])  # calls, tokens, s
    for s in steps:
        commands[s.key][0] += 1
        commands[s.key][1] += s.failed
        commands[s.key][2] += s.retry
        tools[s.tool][0] += 1
        tools[s.tool][1] += s.tokens
        tools[s.tool][2] += s.seconds or 0.0
    failing = sorted((k for k, v in commands.items() if v[1]), key=lambda k: (-commands[k][1], k))
    return {
        "transcripts": len(trajectories),
        "calls": len(steps),
        "failed": sum(s.failed for s in steps),
        "retries": sum(s.retry for s in steps),
        "tokens": sum(t.tokens for t in trajectories),
        "commands": [
            {
                "key": k,
                "calls": commands[k][0],
                "failed": commands[k][1],
                "retries": commands[k][2],
            }  # fmt: skip
            for k in failing[:top]
        ],
        "files": _files(trajectories)[:top],
        "tools": [
            {"tool": k, "calls": int(v[0]), "tokens": round(v[1]), "seconds": round(v[2], 1)}
            for k, v in sorted(tools.items(), key=lambda i: (-i[1][1], i[0]))[:top]
        ],
    }


def file_kind(path: str) -> str:
    """``path`` with its unit's folder under ``exchange/`` as ``*``, so units add up.

    Each experiment reads its own copy of the same files. A unit's exchange folder is not
    published. So the mining counts the kind of file, not the unit's file.

    Args:
        path: A redacted path that a ``Read`` call read.

    Returns:
        The path, with ``exchange/<unit>/`` as ``exchange/*/``.

    Examples:
        >>> file_kind("exchange/ev.json")  # tests/test_trajectories.py has unit folders
        'exchange/ev.json'
    """
    return EXCHANGE_UNIT.sub("exchange/*/", path)


def _files(trajectories: list[Trajectory]) -> list[dict[str, Any]]:
    """Each kind of file that a ``Read`` call read: its transcripts, reads and characters.

    Args:
        trajectories: The trajectories.

    Returns:
        One row per file. The files that the most transcripts read come first, then the
        files with the most characters.
    """
    files: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # transcripts, reads, chars
    for t in trajectories:
        read = [(file_kind(s.argument), s.chars) for s in t.steps if s.tool == "Read"]
        for path in {path for path, _ in read}:
            files[path][0] += 1
        for path, chars in read:
            files[path][1] += 1
            files[path][2] += chars
    return [
        {"path": p, "transcripts": v[0], "reads": v[1], "chars": v[2]}
        for p, v in sorted(files.items(), key=lambda i: (-i[1][0], -i[1][2], i[0]))
    ]


def report(mined: dict[str, Any]) -> list[str]:
    """The lines that print the result of :func:`mine`.

    Args:
        mined: The result of :func:`mine`.

    Returns:
        The totals, then one table each for commands, files and tools.

    Examples:
        >>> report(mine([]))[0]
        '0 transcripts: 0 calls, 0 failed, 0 retries, 0 tokens'
    """
    lines = [
        f"{mined['transcripts']} transcripts: {mined['calls']} calls, {mined['failed']} "
        f"failed, {mined['retries']} retries, {mined['tokens']:,} tokens",
        "",
        "Calls that fail most (failed/calls, retries):",
    ]
    lines += [
        f"  {c['failed']}/{c['calls']} {c['retries']}  {c['key'] or '(no command word)'}"
        for c in mined["commands"]
    ]
    lines += ["", "Files that most transcripts read (transcripts, reads, characters):"]
    lines += [
        f"  {f['transcripts']} {f['reads']} {f['chars']:,}  {f['path']}" for f in mined["files"]
    ]
    lines += ["", "Tools by tokens (calls, tokens, seconds); a request's tokens split evenly:"]
    lines += [f"  {t['calls']} {t['tokens']:,} {t['seconds']}  {t['tool']}" for t in mined["tools"]]
    return lines
