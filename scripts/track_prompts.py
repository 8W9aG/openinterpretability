"""Explain the tracked prompts again, so each prompt's page shows its coverage over time (#4327).

``data/tracked-prompts.json`` lists a few fixed prompts for each configured model. Each
release runs ``open-interpretability explain <prompt> --record --no-land`` on each one.
That calls no LLM. It writes a new record to ``wiki/explanations/``, against the
registry as it stands that day. The prompt's page lists its explanations by date, so the
records show how far the registry explains a fixed answer as it grows::

    uv run python scripts/track_prompts.py

The ``release`` skill's project file runs it, and the records go in the release PR.

The default device is the CPU, because CI reproduces the records on the CPU. A GPT-2
record made on MPS did not reproduce there, and nor did pythia-70m records made on CUDA
(#8340). Each prompt's stage lines show, and the time that the prompt took prints after
it, so that the release step knows its cost. Run one model at a time with ``--model``.

The cost of one prompt, measured on 2026-12-03 (#8340):

- pythia-70m and GPT-2, on the CPU: from under 1 min to about 4 min, with under 2 GB.
- Qwen2.5-0.5B, on the CPU: about 2 min, with a peak of 4 GB.
- Qwen2.5-1.5B, on a 12 GB CUDA GPU: 1–7 min, with 10 GB of RAM and 7 GB of GPU memory.
- Qwen2.5-1.5B, on the CPU: about 70 min, with a peak of 10 GB, on a busy Mac.

On Qwen2.5-1.5B, most of the time is the greedy plan (``explain`` stage 6). For "The sun
rises in the", the plan has 428,760 unit experiments, and it scored 276,646 kept sets. So record
Qwen2.5-1.5B with ``--device cuda`` where a GPU is free. Its CUDA records reproduce on the
CPU. Otherwise run it on the CPU in the background, apart from the other models.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import click

PROMPTS = Path("data/tracked-prompts.json")


def tracked(path: Path = PROMPTS) -> dict[str, list[str]]:
    """The tracked prompts by model, from ``path``.

    Args:
        path: The JSON file. Keys that start with ``_`` are comments.

    Returns:
        Each model's prompts.
    """
    data = json.loads(path.read_text())
    return {model: prompts for model, prompts in data.items() if not model.startswith("_")}


def missing(prompts: dict[str, list[str]], models: list[str]) -> list[str]:
    """The configured models with no tracked prompt.

    Args:
        prompts: The tracked prompts by model.
        models: The configured models.

    Returns:
        The models that have none, in the order given.

    >>> missing({"a": ["x"], "b": []}, ["a", "b", "c"])
    ['b', 'c']
    """
    return [m for m in models if not prompts.get(m)]


def command(model: str, prompt: str, device: str) -> list[str]:
    """The ``explain`` command that records one prompt again, with no LLM.

    Args:
        model: The model.
        prompt: The prompt.
        device: The device option.

    Returns:
        The command's arguments.

    >>> command("m", "p q", "cpu")[2:6]
    ['open-interpretability', 'explain', 'p q', '--model']
    """
    run = ["uv", "run", "open-interpretability", "explain", prompt]
    return [*run, "--model", model, "--device", device, "--record", "--no-land"]


@click.command()
@click.option(
    "--device", default="cpu", show_default=True, help="The device; CI reproduces on the CPU."
)
@click.option("--model", "only", default=None, help="Only this model's prompts.")
def main(device: str, only: str | None) -> None:
    """Record each tracked prompt again, and stop if a configured model has none.

    Args:
        device: The device option for ``explain``.
        only: One model to run, or every model.
    """
    from openinterpretability.planning.planner import configured_models

    prompts = tracked()
    gaps = missing(prompts, list(configured_models()))
    if gaps:
        sys.exit(f"No tracked prompt for {', '.join(gaps)}: add one to {PROMPTS}")
    for model, texts in prompts.items():
        if only and model != only:
            continue  # --model asks for one model
        for prompt in texts:
            click.echo(f"{model}: {prompt}", err=True)
            start = time.monotonic()
            subprocess.run(command(model, prompt, device), check=True)
            click.echo(f"{model}: {prompt}: {time.monotonic() - start:.0f} s", err=True)


if __name__ == "__main__":
    main()
