"""Print the hashed requirements of labinacan and its dependencies, from ``uv.lock`` (#7297).

A workflow that holds a secret runs a script with no project installed::

    python3 scripts/labinacan_requirements.py > "$RUNNER_TEMP/requirements.txt"
    UV_REQUIRE_HASHES=1 uv run --no-project --with-requirements "$RUNNER_TEMP/requirements.txt" \
        python scripts/x.py

Each package is the locked version, and uv checks its hash. A newer release on PyPI cannot
reach the job. The output holds labinacan with no extras, and only what labinacan needs.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "labinacan"


def closure(lock: dict, root: str = PACKAGE) -> set[str]:
    """The names of ``root`` and of every package that it needs, extras left out.

    Args:
        lock: The parsed ``uv.lock``.
        root: The package to start from.

    Returns:
        The normalised names.

    Raises:
        SystemExit: The lock holds no package called ``root``.

    Examples:
        >>> sorted(closure({"package": [{"name": "a", "dependencies": [{"name": "b"}]},
        ...                             {"name": "b"}, {"name": "c"}]}, "a"))
        ['a', 'b']
    """
    deps = {p["name"]: [d["name"] for d in p.get("dependencies", [])] for p in lock["package"]}
    if root not in deps:
        raise SystemExit(f"uv.lock holds no {root} package")
    seen, todo = set(), [root]
    while todo:
        name = todo.pop()
        if name not in seen:
            seen.add(name)
            todo.extend(deps[name])
    return seen


def select(exported: str, names: set[str]) -> str:
    """The entries of a ``uv export`` text whose package is in ``names``.

    Args:
        exported: The text of ``uv export --format requirements-txt``.
        names: The normalised package names to keep.

    Returns:
        The kept entries, each with its hash lines.

    Examples:
        >>> select("a==1 \\\\\\n    --hash=sha256:x\\nb==2 \\\\\\n    --hash=sha256:y\\n", {"b"})
        'b==2 \\\\\\n    --hash=sha256:y\\n'
    """
    kept, keep = [], False
    for line in exported.splitlines():
        if line.lstrip().startswith("#"):
            continue
        if line and not line[0].isspace():
            name = re.match(r"[A-Za-z0-9_.-]+", line).group(0)
            keep = re.sub(r"[-_.]+", "-", name).lower() in names
        if keep and line.strip():
            kept.append(line)
    return "\n".join(kept) + "\n"


def requirements(root: Path = ROOT) -> str:
    """The hashed requirements of labinacan, from the lock in ``root``.

    Args:
        root: The folder with ``uv.lock`` and ``pyproject.toml``.

    Returns:
        A requirements file, for ``uv --with-requirements``.
    """
    lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    exported = subprocess.run(
        [
            "uv",
            "export",
            "--frozen",
            "--no-dev",
            "--no-emit-project",
            "--format",
            "requirements-txt",
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return select(exported, closure(lock))


if __name__ == "__main__":
    sys.stdout.write(requirements(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT))
