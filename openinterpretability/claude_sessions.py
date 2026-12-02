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

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from openinterpretability.explain_backend import claude_bin

DRIVER = "claude-haiku-5-5"  # lands as reliably as larger drivers at a fraction of the cost
MAX_TURNS = 200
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
TOOLS = {
    "experiment": (ALLOWED_TOOLS, DENIED_TOOLS),
    "issue": (ISSUE_ALLOWED_TOOLS, ISSUE_DENIED_TOOLS),
}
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
    max_turns: int = MAX_TURNS
    provider: str = ""  # a provider profile (docs/providers.md) whose environment it uses
    tools: str = "experiment"  # a key of TOOLS

    def command(self, env: dict[str, str] | None = None) -> list[str]:
        """The command line: the provider wrapper, ``claude`` and its arguments.

        Args:
            env: The environment, for ``$CLAUDE_BIN``; the process's by default.

        Returns:
            The arguments to run, with the allowed tools last, as ``claude`` reads them.
            The session loads only the project's settings, which hold the repository's skills
            and agents, so the user's own permissions don't apply to it.

        Examples:
            >>> Session("m", 5).command({})[:4]
            ['claude', '-p', '--output-format', 'json']
            >>> Session("", 5, "deepseek").command({})[:6]
            ['uv', 'run', '--quiet', 'open-interpretability', 'provider', 'exec']
            >>> Session("m", 5, tools="issue").command({})[-1]
            'Bash'
        """
        launch = [claude_bin(env)]
        if self.provider:
            launch = ["uv", "run", "--quiet", "open-interpretability", "provider", "exec",
                      self.provider, "--", *launch]  # fmt: skip
        args = ["-p", "--output-format", "json", "--permission-mode", "acceptEdits",
                "--max-turns", str(self.max_turns)]  # fmt: skip
        if self.driver:
            args += ["--model", self.driver]
        allowed, denied = TOOLS[self.tools]
        args += ["--setting-sources", "project", "--disallowedTools", *denied]
        return [*launch, *args, "--allowedTools", *allowed]

    def run(self, prompt: str, cwd: Path, result: Path, log: Path, ledger: Path) -> int:
        """Run one session on ``prompt`` in ``cwd``. Return ``claude``'s exit code.

        Args:
            prompt: What the session does.
            cwd: The worktree it works in.
            result: Where its JSON result goes (stdout).
            log: Where its stderr goes.
            ledger: The costs ledger that its ``open-interpretability`` commands append to.

        Returns:
            The exit code; not 0 when the session failed, for example at a usage limit.
        """
        env = session_env(os.environ, ledger)
        with open(result, "w") as out, open(log, "a") as err:
            done = subprocess.run(self.command(env), input=prompt, text=True, cwd=cwd,
                                  stdout=out, stderr=err, env=env)  # fmt: skip
        return done.returncode


def session_env(base: dict[str, str] | os._Environ, ledger: Path) -> dict[str, str]:
    """The session's environment: ``base``, its ledger, a context cap and its GitHub token.

    Args:
        base: The environment to start from.
        ledger: The costs ledger.

    Returns:
        A new environment. ``$OPENINTERPRETABILITY_SESSION_GH_TOKEN``, when set, becomes
        ``GH_TOKEN``, so ``gh`` in the session uses that token, not the user's login.
        ``$CLAUDE_CODE_AUTO_COMPACT_WINDOW`` is :data:`COMPACT_WINDOW` unless ``base`` sets it.

    Examples:
        >>> env = session_env({TOKEN_ENV: "t"}, Path("c.jsonl"))
        >>> env["GH_TOKEN"], env[COSTS_ENV], env[COMPACT_ENV]
        ('t', 'c.jsonl', '200000')
        >>> "GH_TOKEN" in session_env({}, Path("c.jsonl"))
        False
        >>> session_env({COMPACT_ENV: "50000"}, Path("c.jsonl"))[COMPACT_ENV]
        '50000'
    """
    env = {COMPACT_ENV: COMPACT_WINDOW, **base, COSTS_ENV: str(ledger)}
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
