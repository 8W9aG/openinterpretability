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
  (:func:`openinterpretability.core.records.transcripts.forbidden_reads`). A blocked read
  that completed
  is written to the usage file, and ``review --probes`` then refuses the probe set.

Only paths in this checkout are blocked. A copy of the registry in another directory is
not.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from openinterpretability.core.paths import DEFAULT_EXCHANGE_DIR, PROBES_SUFFIX
from openinterpretability.core.runtime.isolation_paths import (
    BLOCKED_DIRS as BLOCKED_DIRS,
)
from openinterpretability.core.runtime.isolation_paths import (
    EXCHANGE_DIR_ENV as EXCHANGE_DIR_ENV,
)
from openinterpretability.core.runtime.isolation_paths import (
    NON_REVIEWER_PROMPT_NAMES as NON_REVIEWER_PROMPT_NAMES,
)
from openinterpretability.core.runtime.isolation_paths import (
    NON_REVIEWER_PROMPT_PREFIXES as NON_REVIEWER_PROMPT_PREFIXES,
)
from openinterpretability.core.runtime.isolation_paths import (
    NON_REVIEWER_PROMPT_SUFFIXES as NON_REVIEWER_PROMPT_SUFFIXES,
)
from openinterpretability.core.runtime.isolation_paths import (
    REVIEWER_EXCHANGE_FILES as REVIEWER_EXCHANGE_FILES,
)
from openinterpretability.core.runtime.isolation_paths import (
    _exchange_dirs as _exchange_dirs,
)
from openinterpretability.core.runtime.isolation_paths import (
    _resolve,
    allowed_write,
    blocked_file,
    blocked_search,
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")

TOOLS = ("Read", "Write", "Edit", "Grep")
"""The tools that :func:`forbidden` checks (``Glob`` returns file names only)."""

REVIEWER_AGENTS = frozenset({"neuron-reviewer", "answer-reviewer"})
"""Antigravity subagent names whose tool calls the reviewer isolation hook checks."""

AGY_ALLOWED_TOOLS = frozenset({"send_message", "manage_task", "find_by_name", "list_dir", "Glob"})
"""Antigravity tools a reviewer may call without a path check (messaging and file names)."""

AGY_READ_TOOLS = frozenset({"read_file", "view_file", "Read"})
"""Antigravity read tools whose target paths must pass :func:`blocked_file`."""

_WRITE_NAMES = "write_file edit_file write_to_file replace_file_content multi_replace_file_content"
AGY_WRITE_TOOLS = frozenset((*_WRITE_NAMES.split(), "Write", "Edit"))
"""Antigravity write and edit tools whose target paths must pass :func:`allowed_write`."""

AGY_FILE_TOOLS = AGY_READ_TOOLS | AGY_WRITE_TOOLS
AGY_SEARCH_TOOLS = frozenset({"grep_search", "Grep"})
AGY_FILE_KEYS = ("Path", "AbsolutePath", "TargetFile", "file_path")
AGY_SEARCH_KEYS = ("SearchPath", "Path", "path")


def forbidden(
    tool: str, tool_input: dict[str, Any], cwd: str | Path, root: str | Path
) -> str | None:
    """Return the blocked path that a tool call reads, writes, or searches, or None.

    Args:
        tool: Claude Code tool name such as ``Read`` or ``Grep``.
        tool_input: Tool call arguments as Claude Code passes them.
        cwd: Working directory used to resolve relative paths.
        root: Repository root that :data:`BLOCKED_DIRS` sit under.

    Returns:
        The blocked path, the tool's name when a write has no path, or ``None``.

    Examples:
        >>> root = getfixture("tmp_path")
        >>> forbidden("Read", {"file_path": "logs/run.log"}, root, root)
        'logs/run.log'
        >>> forbidden("Read", {"file_path": "docs/PROTOCOL.md"}, root, root) is None
        True
    """
    root = _resolve(root, cwd)
    if tool == "Read":
        target = tool_input.get("file_path")
        if target and blocked_file(_resolve(target, cwd), root):
            return str(target)
        return None
    if tool in ("Write", "Edit"):
        target = tool_input.get("file_path")
        if not isinstance(target, str) or not target:
            return tool
        if not allowed_write(_resolve(target, cwd), root):
            return target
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


def _write_reason(target: str) -> str:
    """Return the denial message for a write, which says where a reviewer can write.

    Args:
        target: The path from the write or edit call.

    Returns:
        The reason string shown to the reviewer.
    """
    return (
        f"Reviewer isolation (docs/PROTOCOL.md §2): {target} is blocked. A reviewer can "
        f"write only {PROBES_SUFFIX} files in {DEFAULT_EXCHANGE_DIR}/ or "
        f"${EXCHANGE_DIR_ENV}. If your prompt names another path, stop and report it: "
        "the caller must write the prompt again in that directory."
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
    """Return ``value`` when it is a plain conversation ID with safe characters only.

    Args:
        value: Raw field value from the hook event.
        name: Field name for the error message.

    Returns:
        The validated conversation ID string.

    Raises:
        ValueError: When ``value`` is missing, empty, or contains disallowed characters.
    """
    if not isinstance(value, str) or not _SAFE_ID_RE.fullmatch(value):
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


def _arg_paths(args: dict[str, Any], keys: tuple[str, ...]) -> list[str] | None:
    """Return every present path value in ``args`` for ``keys``, or ``None`` if invalid.

    Every key from ``keys`` that appears in ``args`` must hold a non-empty string.

    Args:
        args: Tool call arguments.
        keys: Candidate path key names.

    Returns:
        All present non-empty path strings in ``keys`` order, or ``None`` when any
        present key has a non-string or empty value.
    """
    paths: list[str] = []
    for key in keys:
        if key not in args:
            continue
        value = args[key]
        if not isinstance(value, str) or not value:
            return None
        paths.append(value)
    return paths


def _agy_check_file(
    tool: str, args: dict[str, Any], cwd: str, roots: list[Path], *, write: bool
) -> dict[str, str]:
    """Check an Antigravity read or write tool call against ``roots``.

    Args:
        tool: Antigravity tool name.
        args: Tool call argument mapping.
        cwd: Working directory for resolving relative paths.
        roots: Resolved repository and workspace roots.
        write: True when ``tool`` writes or edits files.

    Returns:
        ``{"decision": "allow"}`` or a denial payload.
    """
    paths = _arg_paths(args, AGY_FILE_KEYS)
    if not paths:
        return _agy_deny(f"Reviewer isolation (docs/PROTOCOL.md §2): {tool} had no path.")
    for target in paths:
        resolved = _resolve(target, cwd)
        if any(blocked_file(resolved, root) for root in roots):
            return _agy_deny(_write_reason(target) if write else _blocked_reason(target))
        if write and not any(allowed_write(resolved, root) for root in roots):
            return _agy_deny(_write_reason(target))
    return {"decision": "allow"}


def antigravity_decision(event: dict[str, Any], checkout: str | Path) -> dict[str, str]:
    """Return the Antigravity ``PreToolUse`` hook decision for ``event``.

    Allows the root conversation and non-reviewer subagents. For reviewer subagents in
    :data:`REVIEWER_AGENTS`, denies blocked paths, writes outside exchange probe sets,
    and any tool outside file, search, and subagent-messaging tools.

    Args:
        event: The Antigravity ``PreToolUse`` JSON payload.
        checkout: The repository root where ``.agents/hooks.json`` lives.

    Returns:
        A dict with ``"decision": "allow"``, or ``"decision": "deny"`` and a ``"reason"``.

    Raises:
        ValueError: When ``toolCall`` or its ``name`` or ``args`` have the wrong shape.

    Examples:
        >>> event = {"conversationId": "c1", "rootConversationId": "c1"}  # the main agent
        >>> antigravity_decision(event, ".")
        {'decision': 'allow'}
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
        return _agy_check_file(tool, args, cwd, roots, write=tool in AGY_WRITE_TOOLS)
    if tool in AGY_SEARCH_TOOLS:
        paths = _arg_paths(args, AGY_SEARCH_KEYS)
        if paths is None:
            return _agy_deny(f"Reviewer isolation (docs/PROTOCOL.md §2): {tool} had no path.")
        for start in paths or [cwd]:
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

    Examples:
        >>> import io
        >>> event = {"tool_name": "Read", "tool_input": {"file_path": "logs/run.log"}}
        >>> getfixture("monkeypatch").setattr(sys, "stdin", io.StringIO(json.dumps(event)))
        >>> main([])  # doctest: +ELLIPSIS
        {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", ...
        0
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
        _deny(_write_reason(hit) if tool in ("Write", "Edit") else _blocked_reason(hit))
    return 0


if __name__ == "__main__":
    sys.exit(main())
