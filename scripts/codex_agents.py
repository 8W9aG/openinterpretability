"""Write Codex CLI custom agents from the Claude Code agents (#9621).

``.claude/agents/<name>.md`` is the one source. The Codex CLI reads project custom agents
from ``.codex/agents/<name>.toml``, each with a ``name``, a ``description`` and
``developer_instructions``. This script writes those files, and ``--check`` fails when one
is out of date, so a test keeps the two in step.

The reviewer agents (``REVIEWER_AGENTS``) are not written. Claude Code and Antigravity
isolate a reviewer with a ``PreToolUse`` hook that knows which subagent makes each call.
A Codex hook does not get that, and Codex can't give one subagent a read-only sandbox. So
under Codex, the review runs outside the session (``scripts/experiment-loop.sh --harness
codex``). The other agents take the session's model, so no ``model`` key is written.

Usage: uv run python scripts/codex_agents.py [--check]
"""

from __future__ import annotations

import sys
from pathlib import Path

from antigravity_agents import split

from openinterpretability.core.isolation import REVIEWER_AGENTS

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / ".claude" / "agents"
TARGET = ROOT / ".codex" / "agents"


def basic(text: str) -> str:
    """``text`` as a one-line TOML basic string.

    Args:
        text: The text.

    Returns:
        The quoted string, with backslashes, quotes and control characters escaped.

    Examples:
        >>> print(basic('a "b" \\\\ c'))
        "a \\"b\\" \\\\ c"
    """
    out = text.replace("\\", "\\\\").replace('"', '\\"')
    return '"' + "".join(f"\\u{ord(c):04x}" if ord(c) < 32 else c for c in out) + '"'


def port(text: str, source: str) -> str:
    """One Codex agent file from one Claude Code agent file.

    Args:
        text: The Claude Code agent file.
        source: Its path, for the generated-file note.

    Returns:
        The Codex file. The body is a TOML multi-line literal string, so it is kept as is.

    Raises:
        ValueError: The body holds three single quotes, which would end the string.

    Examples:
        >>> print(port("---\\nname: p\\ndescription: d\\ntools: Bash\\n---\\n\\nRules.\\n", "s"))
        # Written by scripts/codex_agents.py from s. Don't edit.
        name = "p"
        description = "d"
        developer_instructions = '''
        Rules.
        '''
        <BLANKLINE>
        >>> port("---\\nname: p\\ndescription: d\\n---\\n'''\\n", "s")
        Traceback (most recent call last):
        ...
        ValueError: s: the body can't hold three single quotes
    """
    keys, body = split(text)
    if "'''" in body:
        raise ValueError(f"{source}: the body can't hold three single quotes")
    return "\n".join([
        f"# Written by scripts/codex_agents.py from {source}. Don't edit.",
        f"name = {basic(keys['name'])}",
        f"description = {basic(keys['description'])}",
        f"developer_instructions = '''\n{body.rstrip()}\n'''",
        "",
    ])  # fmt: skip


def ported() -> dict[Path, str]:
    """Every Codex agent file, by its path, from the Claude Code agents but the reviewers.

    Returns:
        The files to write.
    """
    return {
        TARGET / f"{path.stem}.toml": port(path.read_text(), str(path.relative_to(ROOT)))
        for path in sorted(SOURCE.glob("*.md"))
        if path.stem not in REVIEWER_AGENTS
    }


def main(argv: list[str]) -> int:
    """Write the files, or with ``--check`` report the stale ones.

    Args:
        argv: The arguments after the script's name.

    Returns:
        The exit code: 1 when ``--check`` finds a stale, missing or extra file.
    """
    files = ported()
    if "--check" in argv:
        stale = [p for p, text in files.items() if not p.exists() or p.read_text() != text]
        extra = [p for p in TARGET.glob("*.toml") if p not in files]
        for path in stale + extra:
            shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
            print(f"{shown} is out of date: run scripts/codex_agents.py")
        return 1 if stale or extra else 0
    TARGET.mkdir(parents=True, exist_ok=True)
    for path in TARGET.glob("*.toml"):
        if path not in files:
            path.unlink()
    for path, text in files.items():
        path.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
