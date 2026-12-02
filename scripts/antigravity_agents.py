"""Write Antigravity custom subagents from the Claude Code agents (#8430).

``.claude/agents/<name>.md`` is the one source. Antigravity's CLI reads custom subagents
from ``.agents/agents/<name>.md`` (https://antigravity.google/docs/subagents), with its own
frontmatter: a model tier, and its own tool names. This script writes those files, and
``--check`` fails when one is out of date, so a test keeps the two in step.

Claude Code enforces a reviewer's blindness with a ``PreToolUse`` hook
(``openinterpretability/core/isolation.py``). Antigravity has no hooks, so a ported
reviewer is told that nothing enforces the rule. An Antigravity loop records its runs as
``agent_product: antigravity-loop``, which marks those reviews (docs/providers.md).

Usage: uv run python scripts/antigravity_agents.py [--check]
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / ".claude" / "agents"
TARGET = ROOT / ".agents" / "agents"
# Claude Code's model aliases, as Antigravity's tiers.
TIERS = {"opus": "pro", "sonnet": "pro", "haiku": "flash"}
# Claude Code's tools, as the tool names `agy` 1.5.22 lists in a headless session's init
# event. They differ from the docs' example (read_file, write_file), and an unknown name can
# hang a subagent, so they come from the CLI itself.
TOOLS = {
    "Read": ["view_file"],
    "Write": ["write_to_file"],
    "Edit": ["replace_file_content", "multi_replace_file_content"],
    "Bash": ["run_command", "command_status"],
    "Glob": ["find_by_name", "list_dir"],
    "Grep": ["grep_search"],
}
NO_HOOK = (
    "**In Antigravity, no hook enforces the isolation rule below.** Follow it yourself: "
    "read only the prompt file you were given and the skills it names. Records of this "
    "review are marked as run without enforced isolation (`agent_product: antigravity-loop`)."
)


def split(text: str) -> tuple[dict[str, str], str]:
    """The top-level frontmatter keys of an agent file, and its body.

    Args:
        text: The agent file.

    Returns:
        Each top-level key's one-line value, and the text after the frontmatter. A nested
        block such as ``hooks:`` keeps only its key, with an empty value.

    Examples:
        >>> split("---\\nname: a\\ntools: Read, Write\\nhooks:\\n  X: 1\\n---\\n\\nBody\\n")
        ({'name': 'a', 'tools': 'Read, Write', 'hooks': ''}, 'Body\\n')
    """
    _, head, body = text.split("---\n", 2)
    keys = {}
    for line in head.splitlines():
        if line and not line.startswith((" ", "\t")) and ":" in line:
            key, _, value = line.partition(":")
            keys[key.strip()] = value.strip()
    return keys, body.lstrip("\n")


def port(text: str, source: str) -> str:
    """One Antigravity subagent file from one Claude Code agent file.

    Args:
        text: The Claude Code agent file.
        source: Its path, for the generated-file note.

    Returns:
        The Antigravity file.

    Examples:
        >>> out = port("---\\nname: r\\ndescription: d\\ntools: Read, Grep\\nmodel: sonnet\\n"
        ...            "hooks:\\n  P: 1\\n---\\n\\nRules.\\n", ".claude/agents/r.md")
        >>> print(out)  # doctest: +NORMALIZE_WHITESPACE +ELLIPSIS
        ---
        # Written by scripts/antigravity_agents.py from .claude/agents/r.md. Don't edit.
        name: r
        description: "d"
        model: pro
        tools: [view_file, grep_search]
        subagent: true
        mainAgent: false
        commandExecutionPolicy: sandbox
        ---
        <BLANKLINE>
        **In Antigravity, no hook enforces ...
        <BLANKLINE>
        Rules.
    """
    keys, body = split(text)
    names = [t.strip() for t in keys.get("tools", "").split(",")]
    tools = [tool for name in names for tool in TOOLS.get(name, [])]
    policy = "auto" if "run_command" in tools else "sandbox"
    description = keys["description"].replace("\\", "\\\\").replace('"', '\\"')
    head = [
        "---",
        f"# Written by scripts/antigravity_agents.py from {source}. Don't edit.",
        f"name: {keys['name']}",
        f'description: "{description}"',
        f"model: {TIERS.get(keys.get('model', ''), 'inherit')}",
        f"tools: [{', '.join(tools)}]",
        "subagent: true",
        "mainAgent: false",
        f"commandExecutionPolicy: {policy}",
        "---",
        "",
    ]
    note = [NO_HOOK, ""] if "hooks" in keys else []  # the hook is Claude Code's alone
    return "\n".join(head + note) + "\n" + body


def ported() -> dict[Path, str]:
    """Every Antigravity subagent file, by its path, from the Claude Code agents.

    Returns:
        The files to write.
    """
    return {
        TARGET / path.name: port(path.read_text(), str(path.relative_to(ROOT)))
        for path in sorted(SOURCE.glob("*.md"))
    }


def main(argv: list[str]) -> int:
    """Write the files, or with ``--check`` report the stale ones.

    Args:
        argv: The arguments after the script's name.

    Returns:
        The exit code: 1 when ``--check`` finds a stale or missing file.
    """
    files = ported()
    if "--check" in argv:
        stale = [p for p, text in files.items() if not p.exists() or p.read_text() != text]
        extra = [p for p in TARGET.glob("*.md") if p not in files]
        for path in stale + extra:
            shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
            print(f"{shown} is out of date: run scripts/antigravity_agents.py")
        return 1 if stale or extra else 0
    TARGET.mkdir(parents=True, exist_ok=True)
    for path, text in files.items():
        path.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
