"""Fail if any source file or function exceeds its line limit.

Files: at most 500 lines. Tests, configuration, lockfiles, vendored code, the
changelog, the literature index, papers and generated data (audit records and
wiki pages) are exempt.

Functions: at most 40 lines: the signature as one line, plus the body.
Decorators, the parameter list and the docstring do not count, so long Click
option lists are free. Tests are exempt, as for files. For the rare function
that reads better whole, put `# long-function: <reason>` on its `def` line.
(Ruff warns on unknown `# noqa` codes, so the marker is not a noqa.)

Run with `make lint`; CI runs it in the lint step.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_config import generated  # noqa: E402  (a script beside this one)

ROOT = Path(__file__).resolve().parents[1]

MAX_LINES = 500
MAX_FUNCTION_LINES = 40
EXEMPT_MARKER = re.compile(r"#\s*long-function:\s*\S")

EXEMPT = (
    *generated(ROOT),  # the project's generated files (scripts/repo_config.py)
    "tests/*",
    "docs/literature/map.json",  # generated literature map (python -m labinacan.literature_map)
    "schema/*.json",  # generated record schemas, one per protocol version
    "papers/*/results*.jsonl",  # generated result rows of a paper
    "papers/*/rome-memit-cap-*.jsonl",  # generated rows of ROME with MEMIT's cap (#15703)
    "papers/*/memit-rome-cap-*.jsonl",  # generated rows of MEMIT with ROME's cap (#15703)
    "papers/*/growth.jsonl",  # generated rows of a paper's second table (scripts/rome_growth.py)
    "papers/*/addendum-*.jsonl",  # generated result rows of an addendum, outside the frozen hash
    "docs/codebook/codes-*.jsonl",  # generated codes, one record to a line (scripts/codebook.py)
    "papers/*/README.md",  # a paper is one page, however long its argument
    "papers/*/media/*.svg",  # generated figures, one mark to a line (scripts/paper_figures.py)
    "posts/*/media/*.svg",  # a post's generated figures (scripts/figures_explain_post.py)
    "scripts/*_baseline.txt",  # generated ratchet lists, one function to a line, that only shrink
    ".claude/skills/asd-ste100/*",  # vendored as is from danyuchn/asd-ste100-skill
    "CHANGELOG.md",  # one file that grows with each release, not code
    "docs/literature/README.md",  # the literature index, one row for each review (#15596)
    "uv.lock",
    "*.toml",
    "*.yml",
    "*.yaml",
    ".gitignore",
    ".python-version",
    "LICENSE",
)


def tracked_files() -> list[str]:
    """Every tracked or new file that is not exempt."""
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [f for f in out.splitlines() if f and not any(fnmatch(f, p) for p in EXEMPT)]


def function_lengths(source: str) -> dict[str, tuple[int, bool]]:
    """Map each function's qualified name to (length, exempt by marker).

    The signature counts as one line, however it is wrapped. So a Click command's
    parameter list (one per option) doesn't count. The decorators and the docstring
    don't count either. The body counts from the first line after the
    docstring (or the first statement) to the last line.

    Args:
        source: Python source text to inspect.
    """
    lines = source.splitlines()
    found: dict[str, tuple[int, bool]] = {}

    def visit(node: ast.AST, prefix: str) -> None:
        """Walk ``node`` and record each function's line count.

        Args:
            node: AST node whose children to inspect.
            prefix: Qualified name prefix ending with a dot, or empty.
        """
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                name = f"{prefix}{child.name}"
                first = child.body[0]
                if (
                    isinstance(first, ast.Expr)
                    and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)
                ):
                    start = first.end_lineno + 1
                else:
                    start = first.lineno
                length = 1 + max(0, child.end_lineno - start + 1)
                exempt = bool(EXEMPT_MARKER.search(lines[child.lineno - 1]))
                found[name] = (length, exempt)
                visit(child, f"{name}.")
            elif isinstance(child, ast.ClassDef):
                visit(child, f"{prefix}{child.name}.")
            else:
                visit(child, prefix)

    visit(ast.parse(source), "")
    return found


def check_functions(files: list[str]) -> list[str]:
    """One error for each function over :data:`MAX_FUNCTION_LINES`.

    Args:
        files: Paths of files to inspect.
    """
    errors = []
    for name in files:
        if not name.endswith(".py"):
            continue
        try:
            source = Path(name).read_text(encoding="utf-8")
        except FileNotFoundError:
            continue  # deleted but still tracked
        for func, (length, exempt) in function_lengths(source).items():
            if length > MAX_FUNCTION_LINES and not exempt:
                errors.append(
                    f"{name}::{func}: {length} lines (max {MAX_FUNCTION_LINES}); split it, "
                    "or mark the def with `# long-function: <reason>`"
                )
    return errors


def main() -> int:
    """Print every file and function over its limit; return 1 if any is."""
    files = tracked_files()
    too_long = []
    for name in files:
        try:
            with open(name, encoding="utf-8") as fh:
                count = sum(1 for _ in fh)
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue  # binary or deleted files
        if count > MAX_LINES:
            too_long.append((count, name))
    for count, name in sorted(too_long, reverse=True):
        print(f"{name}: {count} lines (max {MAX_LINES}); split it into smaller modules")
    function_errors = check_functions(files)
    for error in function_errors:
        print(error)
    return 1 if too_long or function_errors else 0


if __name__ == "__main__":
    sys.exit(main())
