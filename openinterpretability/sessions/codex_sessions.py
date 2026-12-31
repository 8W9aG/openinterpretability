"""OpenAI Codex CLI (``codex``) sessions for the loops (#9621).

With ``--harness codex``, the experiment and issue loop scripts drive each session with
the Codex CLI in place of Claude Code. This module holds what differs: the command line
and the ``codex exec --json`` events. It turns those events into the same terminal lines
and the same result fields as a Claude Code session. So ``costs``, ``loop-tokens`` and the
budgets read a Codex session as they read any other.

The events are those of ``codex-rs/exec/src/exec_events.rs`` in Codex CLI 0.178.0.
Live sessions of 0.179.0 send the same ones (#9621). Each
line has a ``type``: ``thread.started``, ``turn.started``, ``turn.completed`` (with
``usage``), ``turn.failed``, ``item.started``, ``item.updated``, ``item.completed`` or
``error``. Codex writes no result event. :class:`Stream` gathers the result from the last
agent message and the usage of each turn.

Skills reach Codex through ``.agents/skills``, a link to ``.claude/skills``. Subagents come
from ``.codex/agents``, which ``scripts/codex_agents.py`` writes. A ``PreToolUse`` hook in
Codex does not say which subagent made a call. So the reviewer agents are not ported, and
the loop refuses a reviewer that the Codex session would answer.

Codex ignores ``.codex/agents`` in a folder that it does not trust, and says so only on
stderr. So the loop refuses to start in such a folder (:func:`trusted`).
"""

from __future__ import annotations

import os
import subprocess
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from openinterpretability.core.runtime.session_lines import block

CODEX_ENV = "CODEX_BIN"
PRODUCT = "codex-loop"  # agent_product of the records a Codex loop makes
# The top-level event types of `codex exec --json`.
EVENTS = frozenset({
    "thread.started", "turn.started", "turn.completed", "turn.failed",
    "item.started", "item.updated", "item.completed", "error",
})  # fmt: skip


def codex_bin(env: dict[str, str] | None = None) -> str:
    """The ``codex`` binary: ``$CODEX_BIN``, else ``codex`` on the path.

    Args:
        env: The environment; the process's by default.

    Returns:
        The program to run.

    Examples:
        >>> codex_bin({}), codex_bin({CODEX_ENV: " /opt/codex "})
        ('codex', '/opt/codex')
    """
    source = os.environ if env is None else env
    return source.get(CODEX_ENV, "").strip() or "codex"


def command(driver: str, env: dict[str, str] | None = None) -> list[str]:
    """The ``codex exec`` command line for one headless session, with the prompt on stdin.

    Every tool call is approved and the sandbox is off
    (``--dangerously-bypass-approvals-and-sandbox``), as for ``agy`` (#8430). The session
    must reach the network for ``gh`` and ``git push``, which Codex's sandbox blocks. Codex
    has no turn limit, so none is passed.

    Args:
        driver: The model (``-m``), or "" for Codex's own default.
        env: The environment, for ``$CODEX_BIN``.

    Returns:
        The arguments to run. The last, ``-``, makes Codex read the prompt from stdin.

    Examples:
        >>> command("", {})
        ['codex', 'exec', '--json', '--dangerously-bypass-approvals-and-sandbox', '-']
        >>> command("gpt-x", {})[4:]
        ['--model', 'gpt-x', '-']
    """
    args = [codex_bin(env), "exec", "--json", "--dangerously-bypass-approvals-and-sandbox"]
    return [*args, "--model", driver, "-"] if driver else [*args, "-"]


def trusted(folder: Path, env: dict[str, str] | None = None) -> bool:
    """Whether the user's Codex config trusts ``folder``, so that its agents load.

    ``codex exec --trust`` saves the trust in ``$CODEX_HOME/config.toml`` (``~/.codex`` by
    default), under the path of the repository. A linked worktree takes the trust of its
    main checkout, so that path counts too.

    Args:
        folder: The root of a git checkout.
        env: The environment, for ``$CODEX_HOME``; the process's by default.

    Returns:
        True when the config trusts the checkout or its main checkout.

    Examples:
        >>> trusted(Path("."), {"CODEX_HOME": "/no/such/folder"})
        False
    """
    source = os.environ if env is None else env
    home = Path(source.get("CODEX_HOME") or Path.home() / ".codex")
    try:
        projects = tomllib.loads((home / "config.toml").read_text()).get("projects", {})
    except FileNotFoundError:
        return False
    git = ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"]
    common = subprocess.run(git, cwd=folder, capture_output=True, text=True, check=True).stdout
    roots = {str(folder.resolve()), str(Path(common.strip()).resolve().parent)}
    return any(projects.get(root, {}).get("trust_level") == "trusted" for root in roots)


def is_codex(event: dict) -> bool:
    """Whether ``event`` is one of Codex's, not Claude Code's.

    Args:
        event: A decoded line of the stream.

    Returns:
        True for a Codex event type.

    Examples:
        >>> is_codex({"type": "turn.completed"}), is_codex({"type": "result"})
        (True, False)
    """
    return event.get("type") in EVENTS


def _text(text: object) -> str:
    """``text`` whole, without white space at its ends (#8850).

    Args:
        text: Any value; a non-string reads as "".

    Returns:
        The text, which can have more than one line.

    Examples:
        >>> _text("  a   b\\nc "), _text(None)
        ('a   b\\nc', '')
    """
    return text.strip() if isinstance(text, str) else ""


def item_lines(item: dict, started: bool) -> list[str]:
    """The terminal lines for one Codex item, as for a Claude Code session.

    A tool call prints when it starts. A message, a file change or an error prints when it
    is done, because only then is it whole. Nothing is cut (#8850).

    Args:
        item: The ``item`` of an ``item.started`` or ``item.completed`` event.
        started: True for ``item.started``.

    Returns:
        Zero or more lines.

    Examples:
        >>> item_lines({"type": "command_execution", "command": "make  check"}, True)
        ['shell: make  check']
        >>> item_lines({"type": "command_execution", "command": "make check"}, False)
        []
        >>> item_lines({"type": "agent_message", "text": "Planning.\\nMore"}, False)
        ['| Planning.', '| More']
        >>> item_lines({"type": "file_change", "changes": [{"path": "a.py"}, {"path": "b"}]},
        ...            False)
        ['edit: a.py, b']
        >>> item_lines({"type": "collab_tool_call", "tool": "spawn_agent",
        ...             "prompt": "neuron-proposer: ev.prompt.md"}, True)
        ['subagent: neuron-proposer: ev.prompt.md']
        >>> item_lines({"type": "error", "message": "slow"}, False)
        ['error: slow']
        >>> item_lines({"type": "collab_tool_call", "tool": "spawn_agent", "prompt": None}, True)
        ['subagent: started']
    """
    kind = item.get("type")
    if started:
        if kind == "command_execution":
            return block("shell: ", _text(item.get("command")), "  ")
        if kind == "collab_tool_call" and item.get("tool") == "spawn_agent":
            # Codex 0.179.0 sends no prompt with this event.
            return block("subagent: ", _text(item.get("prompt")) or "started", "  ")
        if kind == "mcp_tool_call":
            return [f"{item.get('server')}.{item.get('tool')}"]
        if kind == "web_search":
            return block("web_search: ", _text(item.get("query")), "  ")
        return []
    if kind == "agent_message" and (text := _text(item.get("text"))):
        return block("| ", text, "| ")
    if kind == "file_change":
        paths = [str(c.get("path", "")) for c in item.get("changes") or [] if isinstance(c, dict)]
        return [f"edit: {', '.join(paths)}"]
    if kind == "error":
        return block("error: ", _text(item.get("message")), "  ")
    return []


@dataclass
class Stream:
    """What a Codex session's events add up to: its final message, turns, tokens and error."""

    text: str = ""  # the last agent message
    turns: int = 0  # the completed and failed turns
    error: str = ""  # the last turn failure or stream error
    usage: dict[str, int] = field(default_factory=dict)  # summed over the turns

    def lines(self, event: dict) -> list[str]:
        """Take in one Codex event, and return its terminal lines.

        Args:
            event: One Codex event.

        Returns:
            Zero or more lines.

        Examples:
            >>> s = Stream()
            >>> s.lines({"type": "thread.started", "thread_id": "t"})
            ['session started']
            >>> s.lines({"type": "item.completed",
            ...          "item": {"type": "agent_message", "text": "RESULT: none x"}})
            ['| RESULT: none x']
            >>> s.lines({"type": "turn.completed", "usage": {"input_tokens": 9}})
            ['turn: RESULT: none x']
            >>> s.turns, s.usage["input_tokens"], s.text
            (1, 9, 'RESULT: none x')
        """
        kind = event.get("type")
        if kind == "thread.started":
            return ["session started"]
        if kind in ("item.started", "item.completed"):
            item = event.get("item") or {}
            # Codex writes no result event: its last message is the session's reply.
            if kind == "item.completed" and item.get("type") == "agent_message":
                self.text = str(item.get("text") or "")
            return item_lines(item, kind == "item.started")
        if kind == "turn.completed":
            self.turns += 1
            # Each turn reports only its own tokens, so the session's are their sum.
            for key, value in (event.get("usage") or {}).items():
                if isinstance(value, int):
                    self.usage[key] = self.usage.get(key, 0) + value
            return block("turn: ", self.outcome(), "  ")
        if kind in ("turn.failed", "error"):
            self.turns += kind == "turn.failed"  # a stream error is not a turn of its own
            failure = event.get("error") if kind == "turn.failed" else event
            self.error = str((failure or {}).get("message") or "") or kind
            return ["turn: " + self.error]
        return []

    def feed(self, event: dict, echo: Callable[[str], None], model: str) -> dict:
        """Take in one Codex event, echo its lines, and return the result so far.

        Args:
            event: One Codex event.
            echo: Called with each line.
            model: The driver, for :meth:`claude_result`.

        Returns:
            The session's result up to this event, as :meth:`claude_result` gives it.

        Examples:
            >>> said = []
            >>> Stream().feed({"type": "thread.started"}, said.append, "m")["num_turns"], said
            (0, ['session started'])
        """
        for line in self.lines(event):
            echo(line)
        return self.claude_result(model)

    def outcome(self) -> str:
        """The final message whole, else the error.

        Returns:
            The text, which can have more than one line.

        Examples:
            >>> Stream(text="a\\nb").outcome(), Stream(error="quota").outcome()
            ('a\\nb', 'quota')
        """
        return self.text.strip() or self.error

    def claude_result(self, model: str) -> dict:
        """The session in the fields of a Claude Code JSON result.

        Codex counts cached input tokens inside its input tokens. Claude Code counts them
        apart. So ``inputTokens`` is the uncached part only, as Claude Code reports it.

        Args:
            model: The model that drove it, for ``modelUsage``; "" for Codex's default.

        Returns:
            ``result``, ``num_turns``, ``is_error``, ``subtype`` and ``modelUsage``.

        Examples:
            >>> s = Stream(text="RESULT: none x", turns=1, usage={"input_tokens": 100,
            ...            "cached_input_tokens": 90, "output_tokens": 3})
            >>> out = s.claude_result("")
            >>> out["result"], out["num_turns"], out["is_error"], out["subtype"]
            ('RESULT: none x', 1, False, 'success')
            >>> out["modelUsage"]["codex"]["inputTokens"]
            10
            >>> Stream(error="quota").claude_result("m")["subtype"]
            'error'
        """
        usage = self.usage
        cached = usage.get("cached_input_tokens", 0)
        tokens = {
            "inputTokens": max(usage.get("input_tokens", 0) - cached, 0),
            "outputTokens": usage.get("output_tokens", 0),
            "cacheReadInputTokens": cached,
            "cacheCreationInputTokens": usage.get("cache_write_input_tokens", 0),
        }
        failed = bool(self.error)
        return {
            "type": "result",
            "subtype": "error" if failed else "success",
            "is_error": failed,
            "result": self.text,
            "num_turns": self.turns,
            "modelUsage": {model or "codex": tokens},
            "harness": "codex",
            "codex": {"usage": dict(usage), "error": self.error},
        }
