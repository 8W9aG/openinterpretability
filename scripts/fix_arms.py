"""A fitting harness for the phase 4a arms A–F of the copy-family fix (#7006, #5220 §3).

The arms' code is in ``openinterpretability/fix/`` (#13180). This script runs them.

Each arm makes the base model give the right unit on the copy family's train prompts.
The family is ``docs/analyses/copy-family.jsonl`` (#5232). The arms are these.

- **A** trains a low-rank change of the copy heads' OV. It is a negative control.
- **B** trains a low-rank change of the fact layers' MLP outputs.
- **C** trains the same change on every MLP.
- **D** trains it on random heads, with as many parameters as B.
- **E** puts a few-shot prefix before each prompt. It changes no weight.
- **F** solves a closed-form edit at B's middle layer, with MEMIT's least squares.
  Its AlphaEdit variant keeps the retain prompts' keys unchanged.
- **P** is a placebo: arm B trained on the same prompts. Each prompt has a random unit word
  in place of its right unit (#7151, ``openinterpretability/fix/removal.py``).

Each row also gives two tests of whether the fix removed the failure or hid it (#7151). One
compares the right and the copied unit in cloze form. The other reads the held-out measures
with the fix's mean direction projected out. The first row is the base model's.

Each fit of A–D and F becomes a draft patch (``docs/patches.md``, #5229). The harness
checks it at zero strength and runs the interference report of #5230 on it. Each fit
also writes one row to ``fits.jsonl``, with its measures and the report's summary.
Sub-issue #7007 runs the arms on the real prompts. No fit writes to the registry.

    uv run python scripts/fix_arms.py --device cuda --out runs/fix-arms
"""

from __future__ import annotations

import json
from pathlib import Path

import click
import torch

from openinterpretability.fix.family import FAMILY, MODEL, SEED, Layout, read_family
from openinterpretability.fix.harness import Run, fits
from openinterpretability.fix.removal import base_row


@click.command()
@click.option("--model", "model_name", default=MODEL, show_default=True)
@click.option("--family", "family_file", default=FAMILY, show_default=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
@click.option("--out", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--arms", default="ABCDPEF", show_default=True)
@click.option("--corpus", default="corpus.jsonl", type=click.Path(path_type=Path))
@click.option("--tokens", default=20_000, show_default=True)
@click.option("--wiki-dir", default="wiki", type=click.Path(path_type=Path))
@click.option("--no-report", is_flag=True, help="Skip the interference report of each fit.")
@click.option("--device", default="cpu", show_default=True)
def main(model_name, family_file, out, arms, corpus, tokens, wiki_dir, no_report,
         device):  # pragma: no cover  # fmt: skip
    """Fit the arms on the family's train prompts, and write ``fits.jsonl`` under OUT.

    Args:
        model_name: The base model.
        family_file: The family's JSONL file.
        out: The run's folder.
        arms: The arms to fit.
        corpus: The corpus of the reports and of arm F's second moment.
        tokens: Corpus tokens in each sample.
        wiki_dir: The registry that the reports read.
        no_report: Skip the reports.
        device: The model's device.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.interference.keep import sample_windows

    torch.manual_seed(SEED)
    runner = _load_runner(model_name, device, "float32")
    for p in runner.model.parameters():
        p.requires_grad_(False)
    run = Run(runner, model_name, read_family(family_file), out, corpus, tokens, wiki_dir,
              device, not no_report)  # fmt: skip
    batches = sample_windows(runner.tokenizer, tokens, corpus)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "fits.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps(base_row(runner.model, runner.tokenizer, run.family)) + "\n")
        for row in fits(run, arms, Layout(), batches):
            f.write(json.dumps(row) + "\n")
            f.flush()
            click.echo(json.dumps({k: row[k] for k in ("arm", "heldout", "retain") if k in row}))


if __name__ == "__main__":
    main()
