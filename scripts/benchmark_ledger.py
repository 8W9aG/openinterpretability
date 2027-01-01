"""The ledger of benchmark runs: one row per run of the Benchmarks workflow (issue #4011).

The workflow (``.github/workflows/benchmarks.yml``) measures memory
(``scripts/memory_benchmark.py``) and time (``scripts/perf_bench.py``). Then:

* ``check`` compares the run with the median of the last :data:`WINDOW` rows from the same
  runner. It exits 1 if a measure grew past its tolerance. With fewer than
  :data:`MIN_HISTORY` earlier rows it only reports.
* ``append`` adds the run to :data:`LEDGER`. The workflow commits the ledger through a
  pull request that merges by itself, so the library's performance is on record through
  time.

Rows count as the same runner when the OS, the architecture, the CPU count, the device and
the host are the same. The host is the kernel's flavour, such as ``aws`` or ``azure``.
GitHub runs ``ubuntu-latest`` on both, and AWS hosts run about 1.6 times as fast as Azure
hosts (issue #14222). The kernel's version and the runner's image change often, so they
don't count. Each row also records the runner's CPU model, but it isn't a runner key yet
(issue #14233).

    python scripts/benchmark_ledger.py check --memory memory.json --perf perf.json
    python scripts/benchmark_ledger.py append --memory memory.json --perf perf.json \\
        --commit "$GITHUB_SHA" --run "$GITHUB_RUN_ID"
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path

LEDGER = Path("docs/analyses/benchmark-ledger.jsonl")
WINDOW = 7
MIN_HISTORY = 3
# Times vary by about a third between runs, peaks by a few percent (docs/analyses/perf.md).
TOLERANCE = {"_s": 1.5, "_mb": 1.25}


# The kernel's flavour in a platform string: "azure" in "Linux-7.0.0-1020-azure-x86_64-…".
_FLAVOUR = re.compile(r"[^-]+-[\d.]+-\d+-([a-z]+)-")


def host(platform: str) -> str:
    """The kernel's flavour that ``platform`` names, such as ``aws``, or "" if it names none.

    Args:
        platform: The ``platform.platform()`` string from perf's machine.
    """
    found = _FLAVOUR.match(platform)
    return found.group(1) if found else ""


def runner(perf: dict) -> dict:
    """The fields that decide whether two runs are comparable, from perf's machine.

    A ledger row has a ``machine`` too, so this also gives the runner of a stored row.

    Args:
        perf: The parsed performance benchmark JSON dictionary, or a ledger row.
    """
    m = perf["machine"]
    platform = m.get("platform", "")
    return {"system": platform.split("-")[0], "arch": m.get("processor"),
            "cpus": m.get("cpus"), "device": m.get("device"), "host": host(platform)}  # fmt: skip


def measures(memory: dict, perf: dict) -> dict[str, float]:
    """Every measure of a run, flat: ``memory/<model>/<field>`` and ``perf/<workload>/<field>``.

    Args:
        memory: The parsed memory benchmark JSON dictionary.
        perf: The parsed performance benchmark JSON dictionary.
    """
    out = {}
    for model, fields in memory["models"].items():
        for field, value in fields.items():
            out[f"memory/{model}/{field}"] = value
    for workload, fields in perf["workloads"].items():
        for field, value in fields.items():  # wall_s, cpu_s, peak_mb
            out[f"perf/{workload}/{field}"] = value
    return out


def row(
    memory: dict, perf: dict, commit: str, run: str, when: datetime, cpu_model: str = ""
) -> dict:
    """The ledger row of one run.

    Args:
        memory: The parsed memory benchmark JSON dictionary.
        perf: The parsed performance benchmark JSON dictionary.
        commit: The git commit SHA for the run.
        run: The workflow run identifier.
        when: The UTC timestamp of the run.
        cpu_model: The runner's CPU model, or "" when it is unknown.
    """
    return {
        "date": when.strftime("%Y-%m-%dT%H:%M:%SZ"), "commit": commit, "run": run,
        "runner": runner(perf), "machine": perf["machine"], "metric": memory.get("metric"),
        "cpu_model": cpu_model, "measures": measures(memory, perf),
    }  # fmt: skip


def read(ledger: Path) -> list[dict]:
    """The ledger's rows, oldest first, or an empty list when no file exists.

    Args:
        ledger: The JSONL ledger file to read.
    """
    if not ledger.exists():
        return []
    return [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line]


def tolerance(name: str) -> float:
    """The tolerance of a measure, by its unit (``_s`` or ``_mb``).

    Args:
        name: The measure key name ending in ``_s`` or ``_mb``.
    """
    return TOLERANCE["_s"] if name.endswith("_s") else TOLERANCE["_mb"]


def check(now: dict, history: list[dict]) -> tuple[list[str], list[str]]:
    """(regressions, notes): each measure past its tolerance times the recent median.

    Args:
        now: The current run's ledger row.
        history: Previous ledger rows to compare against.
    """
    # A row's stored "runner" can lack a field added later, such as "host". So get each
    # row's runner again from its stored machine.
    same = [r for r in history if runner(r) == now["runner"]][-WINDOW:]
    if len(same) < MIN_HISTORY:
        return [], [f"{len(same)} earlier runs on this runner: not compared yet"]
    regressions = []
    for name, value in now["measures"].items():
        before = [r["measures"][name] for r in same if name in r["measures"]]
        if len(before) < MIN_HISTORY:
            continue
        median = statistics.median(before)
        if median > 0 and value > tolerance(name) * median:
            regressions.append(
                f"{name}: {value:g} against a median of {median:g} over {len(before)} runs "
                f"({value / median:.2f}x, past {tolerance(name):g}x)"
            )
    return regressions, [f"compared with the median of {len(same)} runs on this runner"]


def main(argv: list[str] | None = None) -> int:
    """``check`` or ``append`` one run.

    Args:
        argv: Command-line arguments, or None to read ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["check", "append"])
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--perf", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--commit", default="")
    parser.add_argument("--run", default="")
    parser.add_argument("--cpu-model", default="", help="The runner's CPU model.")
    args = parser.parse_args(argv)
    memory = json.loads(args.memory.read_text())
    perf = json.loads(args.perf.read_text())
    now = row(memory, perf, args.commit, args.run, datetime.now(UTC), args.cpu_model)
    if args.action == "append":
        with args.ledger.open("a", encoding="utf-8") as f:
            f.write(json.dumps(now, sort_keys=True) + "\n")
        print(f"Appended run {args.run or '?'} to {args.ledger}")
        return 0
    regressions, notes = check(now, read(args.ledger))
    for note in notes:
        print(note)
    for line in regressions:
        print(f"regression: {line}")
    return 1 if regressions else 0


if __name__ == "__main__":
    sys.exit(main())
