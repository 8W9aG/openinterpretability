"""Run #4104's SPD follow-ups on a Colab GPU, from runs C and D's checkpoints on Drive.

The two items:

1. **One count per site.** ``spd_compare.py`` writes ``spd_curve`` for each checkpoint.
   That is each site's fit when every token keeps its ``k`` most important subcomponents.
   So runs C (random start) and D (neuron start) compare at the same count per site.
2. **A constant learning rate.** Run C continues from its last checkpoint for
   :data:`MORE` steps at a constant ``--lr``. If the gap to run D keeps closing, the
   falling rate, not convergence, had stopped it.

Drive must be mounted at ``/content/drive`` first (``colab drivemount``, which needs a
person). Each result goes back to the run's Drive folder::

    colab exec -s spd4104 -f scripts/spd_followups_colab.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path("/content/drive/MyDrive/openinterpretability")
RUNS = {"C": "gpt2-spd-both-random-50k", "D": "gpt2-spd-both-neurons-50k"}
BRANCH = "research/4104-spd-followups"
REPO = Path("/content/openinterpretability")
STEPS = 50_000  # runs C and D's length
MORE = 10_000  # the continuation's extra steps
# The settings of runs C and D (train_spd_colab.ipynb), with the continuation's changes.
TRAIN = ["--layers", "all", "--eval-every", "1000", "--matrices", "both", "--gate", "layer",
         "--d-gate", "512", "--init", "random", "--coeff-imp", "6e-5",
         "--coeff-ci-output", "10", "--center", "--p-anneal", "0.1", "--imp-eps", "1e-3",
         "--gate-grad-clip", "1.0"]  # fmt: skip


def run(*args: str, cwd: Path = REPO / "scripts") -> None:
    """Run a command, print its output as it comes, and stop on failure.

    Args:
        args: The command and its arguments.
        cwd: Where it runs.
    """
    print("$", " ".join(args), flush=True)
    subprocess.run(args, cwd=cwd, check=True)


def setup() -> None:
    """Clone this branch and install it, keeping Colab's CUDA torch."""
    if not REPO.exists():
        url = "https://github.com/8W9aG/openinterpretability.git"
        run(
            "git", "clone", "--depth", "1", "--branch", BRANCH, url, str(REPO), cwd=Path("/content")
        )
    run(sys.executable, "-m", "pip", "install", "-q", "-e", ".", cwd=REPO)


def compare(folder: Path, name: str) -> None:
    """Write ``spd_compare.py``'s result for ``folder``'s checkpoint as ``name``.

    Args:
        folder: The run's Drive folder.
        name: The output file's name in that folder.
    """
    run(sys.executable, "spd_compare.py", "--checkpoint", str(folder / "checkpoint.pt"),
        "--scan-corpus", str(ROOT / "corpus.jsonl"), "--out", str(folder / name))  # fmt: skip


def main() -> None:
    """Item 1 on both runs, then item 2 on run C, then compare the continuation."""
    if not (ROOT / "corpus.jsonl").exists():
        sys.exit("Mount Drive first: colab drivemount -s <name>")
    setup()
    for run_name in RUNS.values():  # item 1: the equal-count curves
        compare(ROOT / run_name, "compare-4104.json")
    cont = ROOT / f"{RUNS['C']}-constant-lr"  # item 2: continue C at a constant rate
    cont.mkdir(exist_ok=True)
    if not (cont / "checkpoint.pt").exists():
        shutil.copy(ROOT / RUNS["C"] / "checkpoint.pt", cont / "start.pt")
    resume = cont / ("checkpoint.pt" if (cont / "checkpoint.pt").exists() else "start.pt")
    log = (cont / "train.log").open("a")
    args = [sys.executable, "train_spd.py", *TRAIN, "--steps", str(STEPS + MORE),
            "--lr-schedule", "constant", "--scan-corpus", str(ROOT / "corpus.jsonl"),
            "--out", str(cont), "--resume", str(resume)]  # fmt: skip
    print("$", " ".join(args), flush=True)
    subprocess.run(args, cwd=REPO / "scripts", check=True, stdout=log, stderr=subprocess.STDOUT)
    compare(cont, "compare-4104.json")
    print("done", flush=True)


if __name__ == "__main__":
    main()
