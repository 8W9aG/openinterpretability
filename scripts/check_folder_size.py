"""Fail if a folder of the package holds more than its limit of files (#8481).

The check counts the tracked files directly in each folder of the package, not the files in
its subfolders. Every tracked file counts: modules, ``__init__.py``, templates and data.

The check is a ratchet. ``scripts/folder_size_baseline.txt`` gives the count that each
folder over the limit may still hold. The check fails in three cases. A listed folder
grows. A folder that is not listed goes over the limit. A listed folder shrinks, and its
line stays the same. So the list only shrinks. Delete the list when it is empty.

    python3 scripts/check_folder_size.py            # check
    python3 scripts/check_folder_size.py --update   # write the baseline from the counts now
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "openinterpretability"
MAX_FILES = 25
BASELINE = ROOT / "scripts" / "folder_size_baseline.txt"


def tracked(root: Path = ROOT, package: str = PACKAGE) -> list[str]:
    """The tracked files of ``package``, as paths relative to ``root``.

    Args:
        root: The repository's root.
        package: The package folder, relative to ``root``.

    Returns:
        The paths, as git lists them.
    """
    out = subprocess.run(
        ["git", "ls-files", "--", package],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [line for line in out.splitlines() if line]


def folder_counts(paths: list[str]) -> dict[str, int]:
    """The number of files directly in each folder of ``paths``.

    Args:
        paths: File paths, with ``/`` between the parts.

    Returns:
        ``{folder: files}``. A file in a subfolder counts for the subfolder only.

    Examples:
        >>> folder_counts(["p/a.py", "p/b.py", "p/sub/c.py"])
        {'p': 2, 'p/sub': 1}
    """
    return dict(sorted(Counter(str(PurePosixPath(p).parent) for p in paths).items()))


def compare(now: dict[str, int], allowed: dict[str, int], limit: int = MAX_FILES) -> list[str]:
    """One problem for each folder that breaks the limit or the ratchet.

    Args:
        now: The files in each folder now.
        allowed: The baseline: the files that each listed folder may still hold.
        limit: The most files that a folder that is not listed may hold.

    Returns:
        The problems, sorted by folder. An empty list means the check passes.

    Examples:
        >>> compare({"p": 26, "q": 30, "r": 3}, {"q": 31, "r": 27, "s": 40}, limit=25)[0]
        'p: 26 files (max 25); move some into a subfolder'
        >>> compare({"q": 31}, {"q": 30}, limit=25)
        ['q: 31 files (the baseline allows 30); move some into a subfolder']
    """
    problems = {}
    for folder, n in now.items():
        cap = allowed.get(folder, limit)
        if n > cap:
            why = f"the baseline allows {cap}" if folder in allowed else f"max {limit}"
            problems[folder] = f"{folder}: {n} files ({why}); move some into a subfolder"
    for folder, cap in allowed.items():
        n = now.get(folder, 0)
        if n <= limit:
            problems[folder] = (
                f"{folder}: {n} files, at most {limit}; remove its line from the baseline"
            )
        elif n < cap:
            problems[folder] = f"{folder}: {n} files; lower its line in the baseline to {n}"
    return [problems[folder] for folder in sorted(problems)]


def read_baseline(path: Path = BASELINE) -> dict[str, int]:
    """The baseline: ``<count> <folder>`` on each line, with ``#`` comments.

    Args:
        path: The baseline file.

    Returns:
        ``{folder: count}``, or ``{}`` when the file is missing.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     f = Path(tmp) / "b.txt"
        ...     _ = f.write_text("# comment\\n\\n30 p/sub\\n")
        ...     read_baseline(f), read_baseline(Path(tmp) / "missing.txt")
        ({'p/sub': 30}, {})
    """
    if not path.exists():
        return {}
    rows = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    pairs = (row.split(maxsplit=1) for row in rows if row and not row.startswith("#"))
    return {folder: int(n) for n, folder in pairs}


def write_baseline(now: dict[str, int], path: Path = BASELINE, limit: int = MAX_FILES) -> int:
    """Write the folders over ``limit`` as the baseline, the largest first.

    Args:
        now: The files in each folder now.
        path: The baseline file.
        limit: The most files that a folder may hold with no line.

    Returns:
        The number of folders written.
    """
    head = (
        "# The files that each package folder may still hold "
        "(scripts/check_folder_size.py, #8481).\n"
        "# <files> <folder>. Lower a line when a folder loses files. Delete this file "
        "when it is empty.\n"
    )
    over = sorted(((n, f) for f, n in now.items() if n > limit), key=lambda r: (-r[0], r[1]))
    path.write_text(head + "".join(f"{n} {f}\n" for n, f in over), encoding="utf-8")
    return len(over)


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    """Check the package's folders against the limit and the baseline, or write it.

    Args:
        argv: The arguments, or None for the command line's.
        root: The repository's root, with the baseline under ``scripts/``.

    Returns:
        0 when every folder is within its limit and no line can come down, else 1.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update", action="store_true", help="Write the baseline.")
    args = parser.parse_args(argv)
    now, baseline = folder_counts(tracked(root)), root / BASELINE.relative_to(ROOT)
    if args.update:
        print(f"Wrote {write_baseline(now, baseline)} folders to {baseline.name}")
        return 0
    problems = compare(now, read_baseline(baseline))
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
