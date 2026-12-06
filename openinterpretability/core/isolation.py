"""The files that the reviewer agent must not read, and the check that enforces this.

``docs/PROTOCOL.md`` §2 forbids the reviewer from seeing probe activations before its
probe set is final. Records, submissions, agent exchange files, logs and the built site
hold them. Three things use :func:`forbidden` or :func:`antigravity_decision`:

- The ``PreToolUse`` hook of ``.claude/agents/neuron-reviewer.md`` runs this module
  (``python -m openinterpretability.core.isolation``) before each tool call of the reviewer. It
  denies a call that reads, searches (``Grep``) or writes a blocked path.
- The ``PreToolUse`` hook in ``.agents/hooks.json`` runs this module with ``--antigravity``
  before each tool call in Antigravity sessions. It identifies reviewer subagents from their
  subagent descriptor and applies the same path rules.
- ``open-interpretability usage`` reads the reviewer's transcript
  (:func:`openinterpretability.core.transcripts.forbidden_reads`). A blocked read that completed
  is written to the usage file, and ``review --probes`` then refuses the probe set.

Only paths in this checkout are blocked. A copy of the registry in another directory is
not.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from openinterpretability.core.answer_records import ANSWERS_WIKI
from openinterpretability.core.paths import (
    DEFAULT_EXCHANGE_DIR,
    DEFAULT_SUBMISSIONS_DIR,
    DEFAULT_WIKI_DIR,
    PROBE_HARDNESS_DIR,
    PROBES_SUFFIX,
    PROMPT_SUFFIX,
    REVIEWER_DRIFT_DIR,
    experiments_dir,
)

BLOCKED_DIRS = (
    experiments_dir(DEFAULT_WIKI_DIR),
    DEFAULT_WIKI_DIR / ANSWERS_WIKI,  # answer records hold earlier claims' measures (#4778)
    DEFAULT_SUBMISSIONS_DIR,
    DEFAULT_EXCHANGE_DIR,
    Path("dist"),  # the built site (DIST_DIR in the Makefile)
    Path("build"),  # sample records and wikis that `make` builds
    Path("logs"),  # logs of driver sessions
    REVIEWER_DRIFT_DIR,  # the drift panel's expected verdicts and earlier runs (#3199)
    PROBE_HARDNESS_DIR,  # the probe hardness sample, which names the records (#3208)
)
"""Directories, relative to the project root, that hold probe activations."""

REVIEWER_EXCHANGE_FILES = (PROMPT_SUFFIX, PROBES_SUFFIX)
"""Ends of the names of the files in the exchange directory that the reviewer can use.

These are its prompt, its token-check prompt (``<name>.check.prompt.md``) and its answer.
Prompts and probe sets hold no probe activations. Every other file there can, e.g.
``review.log``.
"""

TOOLS = ("Read", "Write", "Edit", "Grep")
"""The tools that :func:`forbidden` checks. The reviewer has no tool that runs code.

``Glob`` is not checked: it gives file names, and a name holds no activations.
"""

REVIEWER_AGENTS = frozenset({"neuron-reviewer", "answer-reviewer"})
"""Antigravity subagent names whose tool calls the reviewer isolation hook checks."""

AGY_ALLOWED_TOOLS = frozenset({"send_message", "manage_task", "find_by_name", "list_dir", "Glob"})
"""Antigravity tools a reviewer may call without a path check (messaging and file names)."""

AGY_FILE_TOOLS = frozenset(
    {
        "read_file",
        "write_file",
        "edit_file",
        "view_file",
        "write_to_file",
        "replace_file_content",
        "multi_replace_file_content",
        "Read",
        "Write",
        "Edit",
    }
)
"""Antigravity file tools whose target path must pass :func:`blocked_file`."""

AGY_SEARCH_TOOLS = frozenset({"grep_search", "Grep"})
"""Antigravity search tools whose start path must pass :func:`blocked_search`."""

AGY_FILE_KEYS = ("Path", "AbsolutePath", "TargetFile", "file_path")
"""Argument keys that carry a file path in Antigravity file tools."""

AGY_SEARCH_KEYS = ("SearchPath", "Path", "path")
"""Argument keys that carry a start path in Antigravity search tools."""


def _resolve(path: str | Path, cwd: str | Path) -> Path:
    """Return ``path`` as an absolute path with symbolic links resolved.

    Args:
        path: File or directory path to resolve.
        cwd: Working directory used when ``path`` is relative.
    """
    return Path(os.path.realpath(Path(cwd) / Path(path).expanduser()))


def _fold(path: Path) -> Path:
    """Return ``path`` in lower case, for a comparison that ignores letter case.

    macOS file systems ignore case by default, so ``WIKI/Experiments`` opens
    ``wiki/experiments``. The checks compare folded paths, so that a change of case
    cannot get past them. On a file system that keeps case, this can block more, never
    less.

    Args:
        path: Resolved path to case-fold before comparison.
    """
    return Path(str(path).casefold())


def _inside(path: Path, parent: Path) -> bool:
    """Return True when ``path`` equals ``parent`` or sits beneath it, ignoring case.

    Args:
        path: Candidate path to test.
        parent: Enclosing directory path.
    """
    path, parent = _fold(path), _fold(parent)
    return path == parent or parent in path.parents


def _reviewer_file(path: Path) -> bool:
    """Return True if the name of ``path`` ends as a reviewer's exchange file does.

    Args:
        path: Candidate exchange file path to check by suffix.
    """
    return path.name.casefold().endswith(tuple(s.casefold() for s in REVIEWER_EXCHANGE_FILES))


def blocked_file(path: Path, root: Path) -> bool:
    """Return True if the reviewer must not read or write the file ``path``.

    ``path`` and ``root`` (the project root) must be resolved.

    Args:
        path: Resolved file path targeted by the reviewer tool call.
        root: Resolved repository root that :data:`BLOCKED_DIRS` sit under.
    """
    for rel in BLOCKED_DIRS:
        blocked = _resolve(rel, root)
        if not _inside(path, blocked):
            continue
        top = _fold(path) == _fold(blocked)
        return not (rel == DEFAULT_EXCHANGE_DIR and not top and _reviewer_file(path))
    return False


def blocked_search(path: Path, root: Path) -> bool:
    """Return True if a search from ``path`` can read a blocked file.

    A search is blocked if it starts in a blocked directory, or in a directory that
    contains one. A search of one allowed file is not blocked. That file can be gone,
    for example when an old transcript is checked, so its name decides.

    Args:
        path: Resolved file or directory where the search starts.
        root: Resolved repository root that :data:`BLOCKED_DIRS` sit under.
    """
    if path.is_file() or (_reviewer_file(path) and not path.is_dir()):
        return blocked_file(path, root)
    return any(
        _inside(path, blocked) or _inside(blocked, path)
        for blocked in (_resolve(rel, root) for rel in BLOCKED_DIRS)
    )


def forbidden(
    tool: str, tool_input: dict[str, Any], cwd: str | Path, root: str | Path
) -> str | None:
    """Return the blocked path that a tool call reads or searches, or None.

    Args:
        tool: Claude Code tool name such as ``Read`` or ``Grep``.
        tool_input: Tool call arguments as Claude Code passes them.
        cwd: Working directory used to resolve relative paths.
        root: Repository root that :data:`BLOCKED_DIRS` sit under.
    """
    root = _resolve(root, cwd)
    if tool in ("Read", "Write", "Edit"):
        target = tool_input.get("file_path")
        if target and blocked_file(_resolve(target, cwd), root):
            return str(target)
        return None
    if tool == "Grep":
        start = _resolve(tool_input.get("path") or cwd, cwd)
        if blocked_search(start, root):
            return str(start)
    return None


def _blocked_reason(hit: str) -> str:
    """Return the denial message naming the blocked path.

    Args:
        hit: The blocked path from the tool call.

    Returns:
        The reason string shown to the reviewer.
    """
    return (
        f"Reviewer isolation (docs/PROTOCOL.md §2): {hit} is blocked. Records, "
        "submissions, exchange files other than prompts and probe sets, logs and the "
        "built site hold probe activations. Read only your prompt and the skills."
    )


def _deny(reason: str) -> None:
    """Print a Claude Code ``PreToolUse`` JSON denial response to stdout.

    Args:
        reason: Explanation shown to the blocked reviewer agent.
    """
    decision = {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": reason,
    }
    print(json.dumps({"hookSpecificOutput": decision}))


def _agy_deny(reason: str) -> dict[str, str]:
    """Return an Antigravity ``PreToolUse`` denial payload.

    Args:
        reason: Explanation returned to the subagent.

    Returns:
        A dict with ``decision`` set to ``"deny"`` and ``reason``.
    """
    return {"decision": "deny", "reason": reason}


def _safe_id(value: Any, name: str) -> str:
    """Return ``value`` when it is a plain conversation ID with no path separators.

    Args:
        value: Raw field value from the hook event.
        name: Field name for the error message.

    Returns:
        The validated conversation ID string.

    Raises:
        ValueError: When ``value`` is missing, empty, or contains path components.
    """
    if not isinstance(value, str) or not value or Path(value).name != value:
        raise ValueError(f"invalid {name}")
    return value


def _antigravity_subagent_type(event: dict[str, Any]) -> str | None:
    """Return the Antigravity subagent ``typeName`` for ``event``, or ``None`` for the root agent.

    Antigravity writes each spawned subagent's descriptor to
    ``<brain_dir>/<parent_id>/.system_generated/subagents/<conversation_id>.json``.
    Workspace hooks run for every conversation, so this lookup separates reviewer subagents
    from the main agent and non-reviewer subagents.

    Args:
        event: The Antigravity ``PreToolUse`` JSON event.

    Returns:
        The subagent's ``typeName``, or ``None`` when the root conversation made the call.

    Raises:
        ValueError: When required identity fields or ``typeName`` are missing.
        FileNotFoundError: When a subagent has no descriptor file under the brain directory.
    """
    cid = _safe_id(event.get("conversationId"), "conversationId")
    root_cid = _safe_id(event.get("rootConversationId"), "rootConversationId")
    if cid == root_cid:
        return None
    artifact_dir = event.get("artifactDirectoryPath")
    if not isinstance(artifact_dir, str) or not artifact_dir:
        raise ValueError("missing artifactDirectoryPath")
    brain_dir = Path(artifact_dir).parent
    descriptor = brain_dir / root_cid / ".system_generated" / "subagents" / f"{cid}.json"
    if not descriptor.is_file():
        # A nested subagent lives under its direct parent conversation, not the root.
        matches = sorted(brain_dir.glob(f"*/.system_generated/subagents/{cid}.json"))
        if not matches:
            raise FileNotFoundError(f"missing subagent descriptor for {cid}")
        descriptor = matches[0]
    info = json.loads(descriptor.read_text())
    type_name = (info.get("subagentDescriptor") or {}).get("typeName")
    if not isinstance(type_name, str) or not type_name:
        raise ValueError(f"missing subagent typeName in {descriptor}")
    return type_name


def _first_str(args: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    """Return the first non-empty string value in ``args`` for ``keys``, or ``None``.

    Args:
        args: Tool call arguments.
        keys: Candidate key names in priority order.

    Returns:
        The first matching non-empty string, or ``None``.
    """
    for key in keys:
        value = args.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def antigravity_decision(event: dict[str, Any], checkout: str | Path) -> dict[str, str]:
    """Return the Antigravity ``PreToolUse`` hook decision for ``event``.

    Allows the root conversation and non-reviewer subagents. For reviewer subagents in
    :data:`REVIEWER_AGENTS`, denies blocked paths and any tool outside file, search, and
    subagent-messaging tools.

    Args:
        event: The Antigravity ``PreToolUse`` JSON payload.
        checkout: The repository root where ``.agents/hooks.json`` lives.

    Returns:
        A dict with ``"decision": "allow"``, or ``"decision": "deny"`` and a ``"reason"``.

    Raises:
        ValueError: When ``toolCall`` or its ``name`` or ``args`` have the wrong shape.
    """
    agent_type = _antigravity_subagent_type(event)
    if agent_type is None or agent_type not in REVIEWER_AGENTS:
        return {"decision": "allow"}
    tool_call = event.get("toolCall")
    if not isinstance(tool_call, dict):
        raise ValueError("missing toolCall")
    tool = tool_call.get("name")
    if not isinstance(tool, str) or not tool:
        raise ValueError("missing toolCall.name")
    raw_args = tool_call.get("args")
    args = {} if raw_args is None else raw_args
    if not isinstance(args, dict):
        raise ValueError("toolCall.args must be an object")
    if tool in AGY_ALLOWED_TOOLS:
        return {"decision": "allow"}
    cwd = event.get("cwd") or str(checkout)
    # Check both the checkout that owns hooks.json and every workspace path Antigravity reports.
    roots = [_resolve(checkout, cwd)] + [
        _resolve(p, cwd) for p in (event.get("workspacePaths") or ()) if isinstance(p, str) and p
    ]
    if tool in AGY_FILE_TOOLS:
        target = _first_str(args, AGY_FILE_KEYS)
        if target is None:
            return _agy_deny(f"Reviewer isolation (docs/PROTOCOL.md §2): {tool} had no path.")
        resolved = _resolve(target, cwd)
        if any(blocked_file(resolved, root) for root in roots):
            return _agy_deny(_blocked_reason(target))
        return {"decision": "allow"}
    if tool in AGY_SEARCH_TOOLS:
        start = _first_str(args, AGY_SEARCH_KEYS) or cwd
        resolved = _resolve(start, cwd)
        if any(blocked_search(resolved, root) for root in roots):
            return _agy_deny(_blocked_reason(str(resolved)))
        return {"decision": "allow"}
    return _agy_deny(
        f"Reviewer isolation (docs/PROTOCOL.md §2): tool {tool} is not allowed for a reviewer."
    )


def main(argv: list[str] | None = None) -> int:
    """Run as a ``PreToolUse`` hook: read the event and deny a blocked call.

    With ``--antigravity``, reads Antigravity's camelCase ``PreToolUse`` payload and prints
    ``{"decision": "allow" | "deny", ...}``. Otherwise runs as Claude Code's ``PreToolUse``
    hook. If the event cannot be checked, the call is denied.

    Args:
        argv: Command-line arguments, or ``None`` to read ``sys.argv[1:]``.

    Returns:
        Exit status 0.
    """
    args = sys.argv[1:] if argv is None else argv
    if "--antigravity" in args:
        try:
            event = json.load(sys.stdin)
            decision = antigravity_decision(event, os.getcwd())
        except Exception as exc:  # noqa: BLE001 - deny when the check itself fails
            decision = _agy_deny(
                f"The reviewer isolation check failed ({exc!r}), so the call is denied."
            )
        print(json.dumps(decision))
        return 0
    try:
        event = json.load(sys.stdin)
        cwd = event.get("cwd") or os.getcwd()
        root = os.environ.get("CLAUDE_PROJECT_DIR") or cwd
        tool = event.get("tool_name", "")  # pragma: no mutate, equivalent: no name is no tool
        hit = forbidden(tool, event.get("tool_input") or {}, cwd, root)
    except Exception as exc:  # noqa: BLE001 - deny when the check itself fails
        _deny(f"The reviewer isolation check failed ({exc!r}), so the call is denied.")
        return 0
    if hit is not None:
        _deny(_blocked_reason(hit))
    return 0


if __name__ == "__main__":
    sys.exit(main())
