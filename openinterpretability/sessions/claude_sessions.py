"""Headless Claude Code sessions, one experiment each (#5831).

``scripts/experiment-loop.sh`` and ``explain --run`` both start ``claude -p`` sessions that
run one experiment through the repository's skills and subagents. This module is the one
launcher for both. It holds the tools that a session may use without asking, the ``claude``
arguments and the provider wrapper. It writes the session's JSON result and its costs
ledger. A session ends its reply with a ``RESULT:`` line, which :func:`result_line` reads.

``open-interpretability claude-session`` runs one session from a prompt on stdin, for the
script. With ``--tools issue`` it runs one ``next-issue`` instead, with the wider tools that
issue work needs (#8393).
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from openinterpretability.agents import dsh_sessions
from openinterpretability.core.agent_names import PRODUCT_ENV
from openinterpretability.core.runtime.session_lines import block, copy_stamped, stamp, utc_now
from openinterpretability.explain.running.explain_backend import claude_bin
from openinterpretability.model_worker import WORKER_ENV, default_socket
from openinterpretability.sessions.agy_sessions import PRODUCT as AGY_PRODUCT
from openinterpretability.sessions.codex_sessions import PRODUCT as CODEX_PRODUCT

DRIVER = ""  # claude's own default model; --driver or a provider names another
MAX_TURNS = 0  # no turn limit: a capped session stops mid-work and wastes its turns
# Tools the session may use without asking. Nothing outside the repository's workflow.
ALLOWED_TOOLS = (
    "Read", "Edit", "Write", "Glob", "Grep", "Skill", "Agent",
    "Bash(uv run open-interpretability:*)", "Bash(make:*)", "Bash(git:*)", "Bash(gh pr:*)",
    "Bash(gh run:*)", "Bash(gh repo view:*)", "Bash(ls:*)", "Bash(cat:*)", "Bash(head:*)",
    "Bash(tail:*)", "Bash(grep:*)", "Bash(jq:*)",
)  # fmt: skip
# Tools the session must not use, also where the project settings allow them for interactive
# work. A session reads untrusted text (corpus documents, records), so it gets no workflow
# runs, API calls, merges, secrets or releases. It also gets no free Python and no git
# configuration, and it can't force or delete a push.
DENIED_TOOLS = (
    "Bash(gh workflow:*)", "Bash(gh api:*)", "Bash(gh pr merge:*)", "Bash(gh secret:*)",
    "Bash(gh release:*)", "Bash(gh repo edit:*)", "Bash(gh auth:*)",
    "Bash(uv run python:*)", "Bash(uv run --no-sync python:*)", "Bash(uv run --with:*)",
    "Bash(uv run --script:*)", "Bash(uv run sh:*)", "Bash(uv run bash:*)",
    "Bash(uv run env:*)", "Bash(git -c:*)", "Bash(git config:*)",
    "Bash(git push --force:*)", "Bash(git push -f:*)", "Bash(git push --delete:*)",
    "Bash(git push -d:*)",
)  # fmt: skip
# An issue session works one eligible issue (scripts/issue_state.py --check). Like an
# interactive `/loop /next-issue`, it merges PRs, comments on issues and runs the
# repository's scripts. So it may use Bash in general (#8393). It gets no secrets, auth or
# repository settings, no git configuration, and no force or delete push.
ISSUE_ALLOWED_TOOLS = (
    "Read", "Edit", "Write", "Glob", "Grep", "Skill", "Agent", "WebFetch", "WebSearch", "Bash",
)  # fmt: skip
ISSUE_DENIED_TOOLS = (
    "Bash(gh secret:*)", "Bash(gh auth:*)", "Bash(gh repo edit:*)", "Bash(git -c:*)",
    "Bash(git config:*)", "Bash(git push --force:*)", "Bash(git push -f:*)",
    "Bash(git push --delete:*)", "Bash(git push -d:*)",
)  # fmt: skip
ASK_ALLOWED_TOOLS = (
    "Agent", "Read", "Write", "Glob", "Grep", "Bash(uv run open-interpretability:*)",
)  # fmt: skip
ASK_DENIED_TOOLS = (
    *DENIED_TOOLS, "Edit", "Skill", "WebFetch", "WebSearch", "Bash(git:*)", "Bash(gh:*)",
    "Bash(make:*)", "Bash(ls:*)", "Bash(cat:*)", "Bash(head:*)", "Bash(tail:*)", "Bash(grep:*)",
    "Bash(jq:*)", "Bash(uv run open-interpretability evidence push:*)",
)  # fmt: skip
ASK_READONLY_ALLOWED_TOOLS = ("Agent", "Read", "Write", "Glob", "Grep")
ASK_READONLY_DENIED_TOOLS = ("Bash", "Edit", "Skill", "WebFetch", "WebSearch")
TOOLS = {
    "experiment": (ALLOWED_TOOLS, DENIED_TOOLS),
    "issue": (ISSUE_ALLOWED_TOOLS, ISSUE_DENIED_TOOLS),
    "ask": (ASK_ALLOWED_TOOLS, ASK_DENIED_TOOLS),
    "ask-readonly": (ASK_READONLY_ALLOWED_TOOLS, ASK_READONLY_DENIED_TOOLS),
}
# The rules that end the prompt of every experiment session, from the script or from
# `explain --run`. The printed steps hold every command and path, so the driver needs no
# skill file. These are the rules that the steps don't print. In 37 sessions on 2026-12-04,
# each experiment had 11.6 failed calls. The session refuses commands of other shapes, and
# drivers checked or waited on workers and subagents (#9216).
SESSION_RULES = """Rules for this session:
- The printed steps are complete, with every command and path filled in. Follow them in
  order. Don't read the skill files: these rules hold what the steps don't print.
- Run each step's command as given, one command per Bash call. Don't add `cd`, `&&`, `;`,
  pipes, `tee`, a redirection, `export`, `env` or a `NAME=value` prefix, and don't write
  files outside the worktree. The session refuses such a command (#6145).
- The model steps start the model worker themselves, and the session sets its socket
  already. Don't start, check or stop the worker.
- Give each subagent only the path of its prompt. A subagent tells you when it finishes:
  don't wait for it with `sleep`, `Monitor`, `McpTaskCheck` or `TaskStop`.
- Write each model ID as `external/<the bare lowercase name that the subagent reports>`,
  for example `external/claude-haiku-5-5`."""
COSTS_ENV = "OPENINTERPRETABILITY_COSTS_LOG"

# Compact a session's context before it nears the full window (#8393).
COMPACT_ENV = "CLAUDE_CODE_AUTO_COMPACT_WINDOW"
COMPACT_WINDOW = "200000"
# A GitHub token for the sessions only, for example one that can push branches and open PRs.
TOKEN_ENV = "OPENINTERPRETABILITY_SESSION_GH_TOKEN"  # noqa: S105 (a variable name)


@dataclass(frozen=True)
class Session:
    """How to start one session: the driver model, its turns, a provider and its tools."""

    driver: str = DRIVER  # "" for claude's own default
    max_turns: int = MAX_TURNS  # 0 for no limit
    provider: str = ""  # a provider profile (docs/providers.md) whose environment it uses
    tools: str = "experiment"  # a key of TOOLS
    stream: bool = False  # stream-json: one event per line, as they happen (#8420)
    harness: str = "claude"  # or "agy", Google's Antigravity CLI (#8430), or "codex" (#9621)
    rules: bool = True  # an experiment driver gets SESSION_RULES; `ask` hands one prompt over

    def command(self, env: dict[str, str] | None = None, prompt: str = "") -> list[str]:
        """The command line: the provider wrapper, ``claude`` and its arguments.

        Args:
            env: The environment, for ``$CLAUDE_BIN``; the process's by default.
            prompt: The prompt, which ``agy`` takes as an argument; ``claude`` and
                ``codex`` read stdin.

        Returns:
            The arguments to run, with the allowed tools last, as ``claude`` reads them.
            The session loads only the project's settings, which hold the repository's skills
            and agents, so the user's own permissions don't apply to it.

        Examples:
            >>> Session("m", 5).command({})[:4]
            ['claude', '-p', '--output-format', 'json']
            >>> Session("", 5, "deepseek").command({})[:6]
            ['uv', 'run', '--quiet', 'open-interpretability', 'provider', 'exec']
            >>> "--max-turns" in Session("m").command({})  # no limit by default
            False
            >>> Session("m", 5, tools="issue").command({})[-1]
            'Bash'
            >>> Session("m", 5, stream=True).command({})[2:5]
            ['--output-format', 'stream-json', '--verbose']
            >>> Session("", 5, harness="agy").command({}, "Go.")[:3]
            ['agy', '-p', 'Go.']
            >>> Session("", 5, harness="codex").command({})[:3]
            ['codex', 'exec', '--json']
        """
        if self.harness == "dsh":
            return dsh_sessions.command(self.driver, env)
        if self.harness == "agy":
            from openinterpretability.sessions import agy_sessions

            return agy_sessions.command(prompt, self.driver, True, env)
        if self.harness == "codex":
            from openinterpretability.sessions import codex_sessions

            return codex_sessions.command(self.driver, env)
        launch = [claude_bin(env)]
        if self.provider:
            launch = ["uv", "run", "--quiet", "open-interpretability", "provider", "exec",
                      self.provider, "--", *launch]  # fmt: skip
        output = ["stream-json", "--verbose"] if self.stream else ["json"]
        args = ["-p", "--output-format", *output, "--permission-mode", "acceptEdits"]
        if self.max_turns > 0:
            args += ["--max-turns", str(self.max_turns)]
        if self.driver:
            args += ["--model", self.driver]
        allowed, denied = TOOLS[self.tools]
        args += ["--setting-sources", "project", "--disallowedTools", *denied]
        return [*launch, *args, "--allowedTools", *allowed]

    def run(self, prompt: str, cwd: Path, result: Path, log: Path, ledger: Path,
            echo: Callable[[str], None] | None = None) -> int:  # fmt: skip
        """Run one session on ``prompt`` in ``cwd``. Return ``claude``'s exit code.

        Args:
            prompt: What the session does.
            cwd: The worktree it works in.
            result: Where its JSON result goes.
            log: Where its stderr goes.
            ledger: The costs ledger that its ``open-interpretability`` commands append to.
            echo: With :attr:`stream`, called with one line per step as it happens.

        Returns:
            The exit code; not 0 when the session failed, for example at a usage limit.
        """
        if self.tools == "experiment" and self.rules:
            prompt = f"{prompt.rstrip()}\n\n{SESSION_RULES}\n"
        env = session_env(os.environ, ledger, cwd)
        products = {"dsh": "dsh-loop", "agy": AGY_PRODUCT, "codex": CODEX_PRODUCT}
        if self.harness in products:  # these always stream, so their result is translated
            env[PRODUCT_ENV] = products[self.harness]  # always: it marks their records (#8430)
        if not self.stream and self.harness == "claude":
            with open(result, "w") as out, open(log, "a") as err:
                done = subprocess.run(self.command(env), input=prompt, text=True, cwd=cwd,
                                      stdout=out, stderr=err, env=env)  # fmt: skip
            return done.returncode
        with open(log, "a") as err:
            proc = subprocess.Popen(self.command(env, prompt), stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                    cwd=cwd, env=env)  # fmt: skip
            # The session's stderr goes to the log with a time on each line (#8850).
            copier = threading.Thread(target=copy_stamped, args=(proc.stderr, err), daemon=True)
            copier.start()
            # The child can exit before it reads the prompt: agy takes it as an argument, and
            # any session can stop early. Then the pipe is broken, and click would exit 1
            # with no message on EPIPE (#14188). So the session's own exit code is returned.
            with contextlib.suppress(BrokenPipeError):
                proc.stdin.write(prompt)
            with contextlib.suppress(BrokenPipeError):
                proc.stdin.close()  # it closes the pipe also when its flush fails
            quiet = echo is None or not self.stream
            # follow() ignores what echo returns, so a mutant that returns 0 is the same.
            ignore = lambda _line: None  # noqa: E731  # pragma: no mutate, equivalent
            if self.harness == "dsh":
                dsh_sessions.follow(
                    proc.stdout, result, ledger, ignore if quiet else echo, self.driver
                )
            else:
                follow(proc.stdout, result, ignore if quiet else echo, self.driver)
            code = proc.wait()
            copier.join()
            return code


def follow(  # long-function: one stream reader for the three harnesses
    lines: Iterable[str],
    result: Path,
    echo: Callable[[str], None],
    model: str = "",
    now: Callable[[], datetime] = utc_now,
) -> None:
    """Read a ``stream-json`` session: echo each step, keep the events and the result.

    Every event goes to ``<result stem>.events.jsonl``. The last ``result`` event goes to
    ``result``, with the fields that ``--output-format json`` writes, so ``costs`` and
    ``loop-tokens`` read it as before (#8420). Its ``num_turns`` is the sum over every
    ``result`` event (#8621). Each echoed line starts with the UTC time at which its event
    was read (#8850).

    Args:
        lines: The session's stdout, one JSON event per line.
        result: Where the result event goes.
        echo: Called with each line that :func:`event_lines` makes.
        model: The driver, for an Antigravity or Codex result's ``modelUsage`` (#8430).
        now: The clock; injected in tests.

    Examples:
        >>> folder = Path(getfixture("tmp_path"))
        >>> said = []
        >>> follow(['{"type": "result", "result": "RESULT: none x"}', "not json"],
        ...        folder / "s.json", said.append, now=lambda: datetime(2026, 12, 3, 14, 5))
        >>> said[0]
        '2026-12-03T14:05:00Z turn: RESULT: none x'
        >>> said[1], json.loads((folder / "s.json").read_text())["result"]
        ('2026-12-03T14:05:00Z done: RESULT: none x', 'RESULT: none x')
        >>> len((folder / "s.events.jsonl").read_text().splitlines())
        2
    """
    from openinterpretability.sessions import agy_sessions as agy
    from openinterpretability.sessions import codex_sessions

    final: dict | str = ""  # pragma: no mutate, equivalent: None is also falsy
    turns = 0  # the requests of every Claude Code result event, added up
    texts: dict[int, str] = {}  # an Antigravity step's text, gathered by step
    codex = codex_sessions.Stream()  # a Codex session, which writes no result event (#9621)
    with open(result.with_suffix(".events.jsonl"), "w") as events:
        for raw in lines:
            events.write(raw if raw.endswith("\n") else raw + "\n")
            events.flush()
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            at = now()  # the time this event was read, for each of its lines
            said = lambda line, at=at: echo(stamp(line, lambda: at))  # noqa: E731
            if codex_sessions.is_codex(event):  # Codex's events, read as Claude Code's (#9621)
                final = codex.feed(event, said, model)
                continue
            if agy.is_agy(event):  # Antigravity's events, read as Claude Code's (#8430)
                for line in agy.lines(event, texts):
                    said(line)
                if event.get("event") == "result":
                    final = agy.claude_result(event.get("result") or {}, model)
                continue
            for line in event_lines(event):
                said(line)
            if event.get("type") == "result":
                turns += event.get("num_turns") or 0
                final = {**event, "num_turns": turns}
    # A session that waits on background subagents ends a turn, and gets a result event,
    # each time it waits. Only the last result event is the session's own end. Its
    # modelUsage adds up over the session. But its num_turns counts only its own turn.
    # So the result keeps the sum of num_turns over every result event (#8621).
    if final:
        for line in block("done: ", _outcome(final), "  "):
            echo(stamp(line, now))
    result.write_text(json.dumps(final) if final else "")


def event_lines(event: dict) -> list[str]:
    """The terminal lines for one ``stream-json`` event: text, tool calls and the end.

    Nothing is cut (#8850): an agent's text comes through with every line, and a tool call
    with its whole argument. A subagent's lines are indented, every line of a block, so the
    reader can tell them from the driver's.

    Args:
        event: One event.

    Returns:
        Zero or more lines.

    Examples:
        >>> call = {"type": "tool_use", "name": "Bash", "input": {"command": "make test"}}
        >>> event_lines({"type": "assistant", "message": {"content": [call]}})
        ['Bash: make test']
        >>> event_lines({"type": "assistant", "parent_tool_use_id": "t1",
        ...              "message": {"content": [{"type": "text", "text": "Hi\\nthere"}]}})
        ['    | Hi', '    | there']
        >>> event_lines({"type": "user"}), event_lines({"type": "system", "subtype": "init"})
        ([], ['session started'])
    """
    kind = event.get("type")
    if kind == "system" and event.get("subtype") == "init":
        return ["session started"]
    if kind == "result":
        return block("turn: ", _outcome(event), "  ")
    if kind != "assistant":
        return []
    indent = "    " if event.get("parent_tool_use_id") else ""
    out = []
    for block_ in (event.get("message") or {}).get("content") or []:
        if not isinstance(block_, dict):
            continue
        if block_.get("type") == "text" and (text := str(block_.get("text", "")).strip()):
            out += block(f"{indent}| ", text, f"{indent}| ")
        elif block_.get("type") == "tool_use":
            head = f"{indent}{block_.get('name')}: "
            out += block(head, full_argument(block_.get("input")), f"{indent}  ")
    return out


# The argument that says what each tool call does, by tool.
ARGUMENTS = {"Bash": "command", "Read": "file_path", "Edit": "file_path", "Write": "file_path",
             "Glob": "pattern", "Grep": "pattern", "Agent": "description", "Skill": "skill",
             "WebFetch": "url", "WebSearch": "query"}  # fmt: skip


def full_argument(arguments) -> str:
    """The first known or string argument of a tool call, whole, with its lines.

    Args:
        arguments: The call's ``input``.

    Returns:
        The argument, or "" when there is none.

    Examples:
        >>> full_argument({"command": "cat <<EOF\\na  b\\nEOF"})
        'cat <<EOF\\na  b\\nEOF'
        >>> full_argument({"n": 1, "x": "y"}), full_argument(None)
        ('y', '')
    """
    if not isinstance(arguments, dict):
        return ""
    for name in ARGUMENTS.values():
        if isinstance(arguments.get(name), str):
            return arguments[name]
    return next((v for v in arguments.values() if isinstance(v, str)), "")


def call_argument(arguments) -> str:
    """:func:`full_argument` on one line, with its runs of white space made one space.

    ``trajectories.py`` stores and matches commands in this form.

    Args:
        arguments: The call's ``input``.

    Returns:
        The argument, or "" when there is none.

    Examples:
        >>> call_argument({"command": "make  test"}), call_argument({"n": 1, "x": "y"})
        ('make test', 'y')
        >>> call_argument(None)
        ''
    """
    return " ".join(full_argument(arguments).split())


def _outcome(event: dict) -> str:
    """A result event's whole text, or its subtype when it has no text.

    Args:
        event: A ``result`` event.

    Returns:
        The text, which can have more than one line.
    """
    text = str(event.get("result", "")).strip()
    return text or str(event.get("subtype", ""))


def session_env(
    base: dict[str, str] | os._Environ, ledger: Path, cwd: Path | None = None
) -> dict[str, str]:
    """The session's environment: ``base``, its ledger, caps, sockets and its GitHub token.

    Args:
        base: The environment to start from.
        ledger: The costs ledger.
        cwd: The worktree that the session works in, for its own worker socket.

    Returns:
        A new environment. ``$OPENINTERPRETABILITY_SESSION_GH_TOKEN``, when set, becomes
        ``GH_TOKEN``, so ``gh`` in the session uses that token, not the user's login.
        ``$CLAUDE_CODE_AUTO_COMPACT_WINDOW`` is :data:`COMPACT_WINDOW` unless ``base`` sets it.
        ``$OPENINTERPRETABILITY_WORKER`` is the worktree's worker socket unless ``base`` sets
        it. A session's tools allow ``uv run open-interpretability`` but no ``export``, so
        the session can't set it itself (#3258). With no worker on that socket, the first
        model step starts one (#9216). Each worktree has its own socket, so that two loops
        don't share a worker that runs one worktree's code.

    Examples:
        >>> env = session_env({TOKEN_ENV: "t"}, Path("c.jsonl"))
        >>> env["GH_TOKEN"], env[COSTS_ENV], env[COMPACT_ENV]
        ('t', 'c.jsonl', '200000')
        >>> "GH_TOKEN" in session_env({}, Path("c.jsonl"))
        False
        >>> session_env({COMPACT_ENV: "50000"}, Path("c.jsonl"))[COMPACT_ENV]
        '50000'
        >>> session_env({}, Path("c.jsonl"))[WORKER_ENV] == str(default_socket())
        True
        >>> env = session_env({}, Path("c.jsonl"), Path("w"))
        >>> env[WORKER_ENV] == str(default_socket(Path("w")))
        True
        >>> session_env({WORKER_ENV: "/tmp/w.sock"}, Path("c.jsonl"))[WORKER_ENV]
        '/tmp/w.sock'
    """
    env = {
        COMPACT_ENV: COMPACT_WINDOW,
        WORKER_ENV: str(default_socket(cwd)),
        **base,
        COSTS_ENV: str(ledger),
    }
    if base.get(TOKEN_ENV):
        env["GH_TOKEN"] = base[TOKEN_ENV]
    return env


def session_text(result: Path) -> str:
    """The session's final message, from its JSON result; "" when it can't be read.

    Args:
        result: The session's JSON result.

    Returns:
        The ``result`` field.

    Examples:
        >>> path = Path(getfixture("tmp_path")) / "s.json"
        >>> _ = path.write_text('{"result": "done"}')
        >>> session_text(path), session_text(path.with_name("missing.json"))
        ('done', '')
    """
    try:
        return str(json.loads(result.read_bytes()).get("result", ""))
    except (OSError, ValueError, AttributeError):
        return ""


def result_line(text: str) -> str | None:
    """The last ``RESULT:`` line of a session's reply, without the prefix.

    Args:
        text: The reply.

    Returns:
        ``<slug> <verdict> <PR url> <merged|open>``, ``none <reason>``, or None.

    Examples:
        >>> result_line("work\\nRESULT: a/L1/N2-positive VERIFIED https://x/pull/3 open\\n")
        'a/L1/N2-positive VERIFIED https://x/pull/3 open'
        >>> result_line("no line") is None
        True
    """
    lines = [line.strip() for line in text.splitlines() if line.strip().startswith("RESULT:")]
    return lines[-1].removeprefix("RESULT:").strip() if lines else None
