"""Say whether a housekeeping workflow is due to act, for triggers that fire too often.

GitHub drops most scheduled runs of this repository, often all of them for hours. So
``expire-claims.yml`` and ``delete-merged-branches.yml`` also start when a Checks run
finishes, which happens many times an hour. This script lets the main job act at most once
in :data:`MINUTES` minutes. It reads the last runs of the workflow, and finds the newest
one in which the main job ran to success. A run whose main job this script skipped does not
count, so a run of skips cannot postpone the job for ever.

    python3 scripts/workflow_due.py --workflow expire-claims.yml --job "<main job name>"

It prints ``true`` or ``false``, for ``$GITHUB_OUTPUT``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime, timedelta

MINUTES = 25  # the least time between two runs of the main job
RUNS = 30  # the runs read, newest first: skipped runs come between the real ones


def due(finished: list[str], now: datetime, minutes: int = MINUTES) -> bool:
    """Return whether the newest successful main job started at least ``minutes`` ago.

    Args:
        finished: The start times of the successful main jobs, as GitHub gives them.
        now: The time now.
        minutes: The least time between two runs.

    Returns:
        True when no job is in the list, or the newest one is old enough.

    Examples:
        >>> now = datetime(2026, 12, 10, 2, 0, tzinfo=UTC)
        >>> due([], now), due(["2026-12-10T01:30:00Z"], now), due(["2026-12-10T01:50:00Z"], now)
        (True, True, False)
    """
    if not finished:
        return True
    newest = max(datetime.fromisoformat(t.replace("Z", "+00:00")) for t in finished)
    return newest <= now - timedelta(minutes=minutes)


def gh_json(path: str) -> dict:  # pragma: no cover - runs gh
    """Return one GitHub REST response.

    Args:
        path: The API path after ``repos/{owner}/{repo}/``.

    Returns:
        The decoded JSON.
    """
    out = subprocess.run(["gh", "api", f"repos/{{owner}}/{{repo}}/{path}"], check=True,
                         capture_output=True, text=True).stdout  # fmt: skip
    return json.loads(out)


def main() -> None:  # pragma: no cover - the command line
    """Print ``true`` if the main job of the workflow is due, else ``false``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workflow", required=True, help="the workflow file name")
    parser.add_argument("--job", required=True, help="the main job's name")
    args = parser.parse_args()
    runs = gh_json(f"actions/workflows/{args.workflow}/runs?per_page={RUNS}")["workflow_runs"]
    finished = []
    for run in runs:
        jobs = gh_json(f"actions/runs/{run['id']}/jobs")["jobs"]
        finished += [j["started_at"] for j in jobs
                     if j["name"] == args.job and j["conclusion"] == "success"]  # fmt: skip
        if finished:
            break  # runs come newest first, so this is the newest real one
    print(str(due(finished, datetime.now(UTC))).lower())


if __name__ == "__main__":  # pragma: no cover
    main()
