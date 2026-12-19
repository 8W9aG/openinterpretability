"""Find which numbers of the registry analyses moved since their write-ups (#3256).

Some write-ups in ``docs/analyses/`` take their numbers from the registry alone. Their
numbers age as experiments are added. ``ANALYSES`` lists them. Each one's write-up has a
stamp line that gives the commit and the record count that its numbers come from::

    **Registry read:** commit `0123abc` (2026-11-14), 2,617 records.

The default run re-runs each analysis into a temporary directory and compares its values
with the committed data file. It prints each value that moved, and each row that was added
or removed. It never writes to ``docs/analyses/``: a person updates the data, the prose and
the stamp together. ``registry-stats`` reads the built parquet, so ``make analyses`` runs
``make build`` first.

    make analyses                                       # build, then the report
    uv run python scripts/analyses_refresh.py --check   # each write-up has a stamp
    uv run python scripts/analyses_refresh.py --stamp   # the stamp line for HEAD
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import click

ROOT = Path(__file__).resolve().parents[1]
ANALYSES_DIR = ROOT / "docs" / "analyses"
EXPERIMENTS = "wiki/experiments"
RECORD_NAME = re.compile(r"/\d{8}T\d{6}Z\.json$")  # a record, not its .md or .json.sig
STAMP = re.compile(
    r"^\*\*Registry read:\*\* commit `(?P<commit>[0-9a-f]{7,40})` "
    r"\((?P<date>\d{4}-\d{2}-\d{2})\), (?P<records>\d{1,3}(?:,\d{3})*) records\.$",
    re.MULTILINE,
)
ABSENT = object()  # a value that one of the two runs lacks
SHOWN = 20  # the moved values printed for each analysis; the rest are counted


@dataclass(frozen=True)
class Analysis:
    """One analysis that the registry alone gives.

    ``args`` follow ``python scripts/<script>``. ``{out}`` is the data file to write, and
    ``{site}`` the built site that holds ``data/registry.parquet``.
    """

    name: str  # the write-up is docs/analyses/<name>.md
    data: str  # the data file in docs/analyses/
    script: str
    args: tuple[str, ...] = ("--out", "{out}")


ANALYSES = (
    Analysis("registry-stats", "registry-stats.jsonl", "registry_stats.py",
             ("--site-dir", "{site}", "--out", "{out}")),
    Analysis("retries", "retries.json", "retries.py"),
    Analysis("rival-readings", "rival-readings.jsonl", "rival_readings.py"),
    Analysis("score-by-range", "score-by-range.jsonl", "score_by_range.py"),
    Analysis("score-bands", "score-bands.jsonl", "score_bands.py"),
    Analysis("protocol-mix", "protocol-mix.json", "protocol_mix.py"),
    Analysis("verified-vs-detection", "verified-vs-detection.json", "verified_vs_detection.py"),
    Analysis("score-sanity", "score-sanity.json", "score_sanity.py"),
    Analysis("score-chance", "score-chance.json", "score_chance.py",
             ("--out", "{out}", "--rows", "{out}.rows.jsonl.gz")),
    Analysis("two-concept-census", "two-concept-census.jsonl", "two_concept_census.py"),
    Analysis("proposer-routing", "proposer-routing.json", "proposer_routing_analysis.py"),
)  # fmt: skip


def record_count(commit: str = "HEAD", root: Path = ROOT) -> int:
    """Return the number of experiment records in the tree of ``commit``.

    Args:
        commit: The commit whose tree to count.
        root: The repository.

    Returns:
        The count of ``wiki/experiments/**/<timestamp>.json`` files.
    """
    names = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", commit, EXPERIMENTS],  # noqa: S607
        cwd=root, capture_output=True, text=True, check=True,
    ).stdout.splitlines()  # fmt: skip
    return sum(1 for name in names if RECORD_NAME.search(name))


def stamp_line(commit: str = "HEAD", root: Path = ROOT) -> str:
    """Return the stamp line for the registry at ``commit``.

    Args:
        commit: The commit that the numbers come from.
        root: The repository.

    Returns:
        The line, with the short SHA, the commit date and the record count.
    """
    sha, date = subprocess.run(
        ["git", "log", "-1", "--format=%h %cs", commit],  # noqa: S607
        cwd=root, capture_output=True, text=True, check=True,
    ).stdout.split()  # fmt: skip
    return f"**Registry read:** commit `{sha}` ({date}), {record_count(commit, root):,} records."


def check(analyses_dir: Path | None = None) -> list[str]:
    """Return one problem for each listed write-up with no stamp, or with more than one.

    Args:
        analyses_dir: The directory of the write-ups, or ``None`` for ``ANALYSES_DIR``.

    Returns:
        The problems, one line each. An empty list means each write-up has one stamp.
    """
    problems = []
    for analysis in ANALYSES:
        path = (analyses_dir or ANALYSES_DIR) / f"{analysis.name}.md"
        if not path.exists():
            problems.append(f"{path}: missing")
            continue
        stamps = STAMP.findall(path.read_text())
        if len(stamps) != 1:
            problems.append(f"{path}: {len(stamps)} stamp lines, expected 1 (`--stamp`)")
    return problems


def _rows(path: Path) -> list:
    """Return the rows of a data file.

    Args:
        path: A ``.jsonl`` file, or a ``.json`` file, which is read as one row.

    Returns:
        The parsed rows.
    """
    text = path.read_text()
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return [json.loads(text)]


def _row_key(row) -> str:
    """Return what names a row: its top-level text, true-false and empty fields.

    Args:
        row: One parsed row.

    Returns:
        Those fields as sorted JSON, or ``""`` when the row has none.
    """
    if not isinstance(row, dict):
        return ""
    named = {k: v for k, v in row.items() if isinstance(v, str | bool) or v is None}
    return json.dumps(named, sort_keys=True) if named else ""


def _values(value, path: str = "") -> dict[str, object]:
    """Return each number, text, true-false and empty value in ``value`` by its path.

    Args:
        value: A parsed JSON value.
        path: The path of ``value`` in its row, such as ``.rates[2].verified``.

    Returns:
        The values by path.
    """
    if isinstance(value, dict):
        items = list(value.items())
    elif isinstance(value, list):
        items = list(enumerate(value))
    else:
        return {path: value}
    found: dict[str, object] = {}
    for key, item in items:
        found |= _values(item, f"{path}[{key}]" if isinstance(key, int) else f"{path}.{key}")
    return found


def _keyed(rows: list) -> dict[str, object]:
    """Return the rows by their key, with ``#n`` after a key that more than one row has.

    Args:
        rows: The parsed rows, in file order.

    Returns:
        Each row by its key (``_row_key``).
    """
    keyed: dict[str, object] = {}
    for row in rows:
        key, n = _row_key(row), 1
        while (named := key if n == 1 else f"{key} #{n}") in keyed:
            n += 1
        keyed[named] = row
    return keyed


def compare(old_rows: list, new_rows: list, *, whole: bool = False) -> dict[str, list]:
    """Return the moved values, and the added and removed rows, of two runs.

    The rows are matched by their key (``_row_key``), not by their place in the file.

    Args:
        old_rows: The rows of the committed data file.
        new_rows: The rows of the re-run.
        whole: Each run is one row, a whole ``.json`` file. Match the two rows, although
            their text can differ.

    Returns:
        ``moved``: ``(row key, path, old, new)`` for each value that changed, with
        ``ABSENT`` for a value that one run lacks. ``added`` and ``removed``: row keys.
    """
    if whole:
        old, new = {"": old_rows[0]}, {"": new_rows[0]}
    else:
        old, new = _keyed(old_rows), _keyed(new_rows)
    moved = []
    for key in old.keys() & new.keys():
        before, after = _values(old[key]), _values(new[key])
        moved += [(key, path, before.get(path, ABSENT), after.get(path, ABSENT))
                  for path in sorted(before.keys() | after.keys())
                  if before.get(path, ABSENT) != after.get(path, ABSENT)]  # fmt: skip
    return {
        "moved": sorted(moved, key=lambda m: (m[0], m[1])),
        "added": sorted(new.keys() - old.keys()),
        "removed": sorted(old.keys() - new.keys()),
    }


def _shown(value: object) -> str:
    """Return a value as the report prints it.

    Args:
        value: The value, or ``ABSENT`` when the run lacks it.

    Returns:
        The value as JSON, or ``absent``.
    """
    return "absent" if value is ABSENT else json.dumps(value)


def report(name: str, diff: dict[str, list]) -> str:
    """Return the report of one analysis's ``compare`` result.

    Args:
        name: The analysis.
        diff: What ``compare`` returned.

    Returns:
        The report: a summary line, then up to ``SHOWN`` lines of each kind.
    """
    moved, added, removed = diff["moved"], diff["added"], diff["removed"]
    if not (moved or added or removed):
        return f"{name}: no value moved\n"
    lines = [f"{name}: {len(moved)} values moved, {len(added)} rows added, "
             f"{len(removed)} rows removed"]  # fmt: skip
    lines += [f"  {key or '(file)'} {path}: {_shown(before)} -> {_shown(after)}"
              for key, path, before, after in moved[:SHOWN]]  # fmt: skip
    if len(moved) > SHOWN:
        lines.append(f"  ... and {len(moved) - SHOWN} more")
    lines += [f"  + {key}" for key in added[:SHOWN]] + [f"  - {key}" for key in removed[:SHOWN]]
    return "\n".join(lines) + "\n"


def rerun(analysis: Analysis, out: Path, site_dir: Path) -> list:
    """Run ``analysis`` into ``out`` and return its rows.

    Args:
        analysis: The analysis to run.
        out: The data file that the run writes.
        site_dir: The built site, for an analysis that reads the parquet.

    Returns:
        The rows of ``out``.
    """
    args = [a.format(out=out, site=site_dir) for a in analysis.args]
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / analysis.script), *args],
        cwd=ROOT, check=True, stdout=subprocess.DEVNULL,
    )  # fmt: skip
    return _rows(out)


@click.command()
@click.option("--check", "check_only", is_flag=True, help="Only check the stamp lines.")
@click.option("--stamp", "stamp_only", is_flag=True, help="Print the stamp line for HEAD.")
@click.option(
    "--site-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=ROOT / "dist",
    show_default=True,
    help="The built site, for the analyses that read data/registry.parquet.",
)
@click.option("--only", multiple=True, help="Re-run only these analyses, by name.")
def main(check_only: bool, stamp_only: bool, site_dir: Path, only: tuple[str, ...]) -> None:
    """Re-run the registry analyses and print which values moved.

    Args:
        check_only: Only check the stamp lines.
        stamp_only: Only print the stamp line for HEAD.
        site_dir: The built site.
        only: The analyses to re-run, or all of them when empty.
    """
    if stamp_only:
        click.echo(stamp_line())
        return
    problems = check()  # the report names each write-up's stamp, so check them first
    for problem in problems:
        click.echo(problem, err=True)
    if problems:
        sys.exit(1)
    if check_only:
        return
    unknown = set(only) - {a.name for a in ANALYSES}
    if unknown:
        raise click.UsageError(f"unknown analyses: {', '.join(sorted(unknown))}")
    click.echo(f"now: {stamp_line()} ({datetime.now(UTC):%Y-%m-%d %H:%M}Z)")
    # The re-runs write to a temporary directory: the committed data must stay as it is.
    with tempfile.TemporaryDirectory() as tmp:
        for analysis in ANALYSES:
            if only and analysis.name not in only:
                continue
            stamp = STAMP.search((ANALYSES_DIR / f"{analysis.name}.md").read_text())
            written = f"{stamp['commit']} ({stamp['records']} records)"
            click.echo(f"{analysis.name}: written at {written}")
            new = rerun(analysis, Path(tmp) / analysis.data, site_dir)
            old = _rows(ANALYSES_DIR / analysis.data)
            whole = analysis.data.endswith(".json")
            click.echo(report(analysis.name, compare(old, new, whole=whole)))


if __name__ == "__main__":
    main()
