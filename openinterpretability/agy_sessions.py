"""Antigravity CLI (``agy``) sessions for the loops (#8430).

With ``--harness agy``, the experiment and issue loop scripts drive each session with
Google's Antigravity CLI in place of Claude Code. This module holds what differs: the
command line and the ``stream-json`` events. It turns those events into the same terminal
lines and the same result fields as a Claude Code session. So ``costs``,
``loop-tokens`` and the budgets read an Antigravity session as they read any other.

The format is Antigravity's documented headless mode
(https://antigravity.google/docs/cli/headless/): events ``init``, ``step_update`` and
``result``, each under an ``event`` key. Skills come from ``.agents/skills`` (a link to
``.claude/skills``), and subagents from ``.agents/agents`` (``scripts/antigravity_agents.py``).
"""

from __future__ import annotations

import os

from openinterpretability.core.runtime.session_lines import block

AGY_ENV = "AGY_BIN"
PRODUCT = "antigravity-loop"  # agent_product of the records an Antigravity loop makes


def agy_bin(env: dict[str, str] | None = None) -> str:
    """The ``agy`` binary: ``$AGY_BIN``, else ``agy`` on the path.

    Args:
        env: The environment; the process's by default.

    Returns:
        The program to run.

    Examples:
        >>> agy_bin({}), agy_bin({AGY_ENV: "/opt/agy"})
        ('agy', '/opt/agy')
    """
    source = os.environ if env is None else env
    return source.get(AGY_ENV, "").strip() or "agy"


def command(prompt: str, driver: str, stream: bool, env: dict[str, str] | None = None) -> list[str]:
    """The ``agy`` command line for one headless session.

    Every tool call is approved (``--dangerously-skip-permissions``), as the maintainer
    decided for these loops (#8430). Antigravity has no turn limit, so none is passed.

    Args:
        prompt: What the session does.
        driver: The model slug (``agy models``), or "" for Antigravity's own default.
        stream: Ask for ``stream-json``, one event per line, as they happen.
        env: The environment, for ``$AGY_BIN``.

    Returns:
        The arguments to run.

    Examples:
        >>> command("Do it.", "", False, {})[:5]
        ['agy', '-p', 'Do it.', '--output-format', 'json']
        >>> command("Do it.", "", False, {})[5:]
        ['--mode', 'accept-edits', '--dangerously-skip-permissions']
        >>> command("Do it.", "gemini-3-pro", True, {})[3:5] + command("x", "m", True, {})[-2:]
        ['--output-format', 'stream-json', '--model', 'm']
    """
    args = [agy_bin(env), "-p", prompt, "--output-format", "stream-json" if stream else "json",
            "--mode", "accept-edits", "--dangerously-skip-permissions"]  # fmt: skip
    return [*args, "--model", driver] if driver else args


def is_agy(event: dict) -> bool:
    """Whether ``event`` is one of Antigravity's (``event`` key), not Claude Code's (``type``).

    Args:
        event: A decoded line of the stream.

    Returns:
        True for Antigravity.

    Examples:
        >>> is_agy({"event": "init"}), is_agy({"type": "result"})
        (True, False)
    """
    return "event" in event and "type" not in event


def _tool_lines(tool: dict | None) -> list[str]:
    """The lines for a step's tool call: its name and its first text argument, whole.

    Args:
        tool: The step's ``tool_info``, or None when the step calls no tool.

    Returns:
        No lines when there is no tool call, else the name and the argument's lines.

    Examples:
        >>> _tool_lines(None)
        []
        >>> _tool_lines({"name": "wait", "parameters": {"Seconds": 5}})
        ['wait: ']
    """
    if not tool:
        return []
    parameters = tool.get("parameters") or {}
    first = next((v for v in parameters.values() if isinstance(v, str)), "")
    return block(f"{tool.get('name')}: ", first, "  ")


def lines(event: dict, texts: dict[int, str]) -> list[str]:
    """The terminal lines for one Antigravity event, as for a Claude Code session.

    Antigravity streams a step's text in pieces (``text_delta``). ``texts`` gathers them
    by step, and the whole text prints when the step is done. Nothing is cut (#8850).

    Args:
        event: One Antigravity event.
        texts: The text of each step so far, by ``step_index``; updated in place.

    Returns:
        Zero or more lines.

    Examples:
        >>> t = {}
        >>> lines({"event": "init"}, t)
        ['session started']
        >>> step = {"step_index": 1, "state": "ACTIVE", "text_delta": "Plan"}
        >>> lines({"event": "step_update", "step_update": step}, t)
        []
        >>> done = {"step_index": 1, "state": "DONE", "text_delta": "ning.\\nMore"}
        >>> lines({"event": "step_update", "step_update": done}, t)
        ['| Planning.', '| More']
        >>> call = {"step_index": 2, "tool_info": {"name": "run_command",
        ...         "parameters": {"CommandLine": "make  check"}}}
        >>> lines({"event": "step_update", "step_update": call}, t)
        ['run_command: make  check']
    """
    kind = event.get("event")
    if kind == "init":
        return ["session started"]
    if kind == "result":
        return block("turn: ", outcome(event.get("result") or {}), "  ")
    if kind != "step_update":
        return []
    step = event.get("step_update") or {}
    index = step.get("step_index", -1)
    out = _tool_lines(step.get("tool_info"))
    for agent in (step.get("subagent_info") or {}).get("subagents") or []:
        out.append(f"subagent: {agent.get('type_name')} ({agent.get('role', '')})")
    # A step's text arrives in pieces: print all of it once, when the step is done (#8850).
    texts[index] = texts.get(index, "") + str(step.get("text_delta") or "")
    if step.get("state") == "DONE" and (text := texts.pop(index).strip()):
        out += block("| ", text, "| ")
    return out


def outcome(result: dict) -> str:
    """An Antigravity result's whole text, else its error, else its status.

    Args:
        result: The ``result`` event's payload.

    Returns:
        The text, which can have more than one line.

    Examples:
        >>> outcome({"response": "a\\nb"}), outcome({"error": "quota"})
        ('a\\nb', 'quota')
        >>> outcome({"status": "ERROR"})
        'ERROR'
    """
    text = str(result.get("response") or result.get("error") or "").strip()
    return text or str(result.get("status", ""))


def claude_result(result: dict, model: str) -> dict:
    """An Antigravity result in the fields of a Claude Code JSON result.

    Args:
        result: The ``result`` event's payload.
        model: The model that drove it, for ``modelUsage``; "" for Antigravity's default.

    Returns:
        ``result``, ``num_turns``, ``is_error``, ``subtype`` and ``modelUsage``, with the
        original payload under ``agy``.

    Examples:
        >>> r = {"response": "RESULT: none x", "status": "SUCCESS", "num_turns": 4,
        ...      "usage": {"input_tokens": 10, "output_tokens": 3, "cache_read_tokens": 90}}
        >>> out = claude_result(r, "")
        >>> out["result"], out["num_turns"], out["is_error"]
        ('RESULT: none x', 4, False)
        >>> sorted(out["modelUsage"]["agy"].values())
        [0, 3, 10, 90]
    """
    usage = result.get("usage") or {}
    tokens = {
        "inputTokens": int(usage.get("input_tokens", 0)),
        "outputTokens": int(usage.get("output_tokens", 0)),
        "cacheReadInputTokens": int(usage.get("cache_read_tokens", 0)),
        "cacheCreationInputTokens": 0,  # Antigravity reports no cache writes
    }
    return {
        "type": "result",
        "subtype": str(result.get("status", "")),
        "is_error": result.get("status") != "SUCCESS",
        "result": str(result.get("response") or ""),
        "num_turns": int(result.get("num_turns", 0)),
        "modelUsage": {model or "agy": tokens},
        "harness": "agy",
        "agy": result,
    }
