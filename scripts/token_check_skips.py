"""Measure how often the token check could be skipped, on stored token-check rounds (#9225).

`review --check-probes` skips the check when Jev flags no label and no probe's label can
depend on a token split. A unit with a split probe always gets the check, whatever Jev
says. So the units with no split probe are an upper bound on the skips, and it needs no
Jev call. For those units, the script also counts the probes that the reviewer changed
after the check: a skip would have lost these changes.

    uv run python scripts/token_check_skips.py ../openinterpretability*/exchange \\
        --out docs/analyses/token-check-skips.json

The stored prompts are read with :func:`label_flag_calibration.read_unit`.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent))

from label_flag_calibration import read_unit  # noqa: E402

# The minutes of one reviewer round of the token check (#9159 A/B, issue #9225).
CHECK_ROUND_MINUTES = 2.0


def report(units: list[dict]) -> dict:
    """Return the skip bound, the changes the skips would lose, and the time they save.

    Args:
        units: The units from ``read_unit``.

    Returns:
        The report.

    >>> r = report([{"split": [False], "fixed": [True]}, {"split": [True], "fixed": [False]}])
    >>> r["units"], r["no_split_units"], r["no_split_changed_probes"], r["split_changed_probes"]
    (2, 1, 1, 0)
    """
    clear = [u for u in units if not any(u["split"])]
    return {
        "units": len(units),
        "probes": sum(len(u["split"]) for u in units),
        "split_probes": sum(sum(u["split"]) for u in units),
        "units_with_changes": sum(any(u["fixed"]) for u in units),
        "changed_probes": sum(sum(u["fixed"]) for u in units),
        "split_changed_probes": sum(
            sp and fx for u in units for sp, fx in zip(u["split"], u["fixed"], strict=True)
        ),
        "median_split_probes": statistics.median(sum(u["split"]) for u in units) if units else 0,
        "no_split_units": len(clear),
        "no_split_units_with_changes": sum(any(u["fixed"]) for u in clear),
        "no_split_changed_probes": sum(sum(u["fixed"]) for u in clear),
        "minutes_saved": len(clear) * CHECK_ROUND_MINUTES,
    }


@click.command()
@click.argument("roots", nargs=-1, type=click.Path(exists=True, path_type=Path))
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(roots: tuple[Path, ...], out: Path) -> None:
    """Report the token-check skips over the stored check prompts under ROOTS.

    Args:
        roots: The folders to search for ``review.check.prompt.md``.
        out: The JSON report to write.
    """
    prompts = sorted({p.resolve() for r in roots for p in r.rglob("review.check.prompt.md")})
    units = [u for u in map(read_unit, prompts) if u is not None]
    result = report(units)
    out.write_text(json.dumps(result, indent=1) + "\n")
    click.echo(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
