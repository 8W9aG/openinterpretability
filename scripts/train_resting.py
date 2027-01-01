"""Train small GPT-2s and record where their MLP neurons rest.

Trained GPT-2 small has its neurons' weights against the mean of the MLP's input. So the
pre-activation h rests near −1 (papers/why-neurons-rest/README.md). Each condition changes
one thing about the training of a small model of the same architecture. The evaluation
windows come from the corpus sample, and the training text leaves those documents out.

    uv run python scripts/train_resting.py train --condition gelu --cache tokens.pt --out runs.jsonl
    uv run python scripts/train_resting.py gpt2 --out runs.jsonl
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import click
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))

from default_on_poles import (
    GPT2,
    load_split,
    read_mlp_inputs,
    write_row,
)
from resting_conditions import BATCH, CONDITIONS
from resting_modules import Activation, warmup
from resting_push import PushRecorder
from train_resting_helpers import (
    PILE_GLOB,
    _layer_stats,
    accumulate,
    build_model,
    checkpoint_path,
    evaluate,
    make_optimizer,
    sample_batch,
    training_tokens,
)

from openinterpretability.cli import _load, resolve_device
from openinterpretability.corpus import DEFAULT_SAMPLE_SEED, DEFAULT_SAMPLE_TOKENS
from openinterpretability.harness.runtime.random_init import random_init_runner

__all__ = [
    "BATCH",
    "CONDITIONS",
    "EVAL_WINDOWS",
    "GRADIENT_CLIP",
    "PILE_GLOB",
    "PUSH_BINS",
    "TOKENIZER",
    "Activation",
    "PushRecorder",
    "_layer_stats",
    "accumulate",
    "build_model",
    "checkpoint_path",
    "cli",
    "evaluate",
    "gpt2",
    "make_optimizer",
    "sample_batch",
    "train",
    "train_command",
    "training_tokens",
    "warmup",
]

TOKENIZER = "openai-community/gpt2"
GRADIENT_CLIP = 1.0
EVAL_WINDOWS = 128
PUSH_BINS = (-1.5, -0.75, -0.25, 0.25, 0.75, 1.5)  # edges of h for --spread-bins


def train(
    name: str,
    seed: int,
    steps: int,
    eval_every: int,
    tokens,
    test_ids,
    device,
    out,
    part,
    push_every: int = 0,
    push_part: str = "push",
    save_every: int = 0,
    save_dir: Path | None = None,
    spread_bins: bool = False,
    micro_batch: int = 0,
) -> None:
    """Train one model and append a row, labelled ``part``, at each evaluation.

    If ``push_every`` is not 0, also append a row labelled ``push_part`` after each
    ``push_every`` steps. The row summarises the push on the rest over those steps.
    If ``spread_bins`` is true, the row also splits the spread term by the bins of h
    that ``PUSH_BINS`` gives.
    If ``save_every`` is not 0, save the weights to ``save_dir`` every ``save_every`` steps,
    as ``checkpoint_path`` names them.
    If ``micro_batch`` is not 0, each step's batch goes through the model in parts of
    ``micro_batch`` windows, as ``accumulate`` does it.

    Args:
        name: Condition key in ``CONDITIONS``.
        seed: Random seed for model initialization and batch sampling.
        steps: Total optimization steps to run.
        eval_every: Evaluation interval in steps.
        tokens: Flat 1D tensor of training token IDs.
        test_ids: Held-out evaluation windows tensor.
        device: Compute device for training.
        out: Output JSONL path for logged rows.
        part: Row ``part`` label for evaluation records.
        push_every: Step interval for push rows, or ``0`` to skip.
        push_part: Row ``part`` label for push records.
        save_every: Checkpoint interval in steps, or ``0`` to skip.
        save_dir: Directory for checkpoints, or ``None``.
        spread_bins: If true, split the push spread term by ``PUSH_BINS``.
        micro_batch: Forward-pass chunk size in windows, or ``0`` for full batch.
    """
    condition = CONDITIONS[name]
    if spread_bins and 0 < micro_batch < condition.batch:
        # The bins centre each token on the batch's mean, which one part does not hold.
        raise click.UsageError(f"{name}: --spread-bins needs a micro-batch of the whole batch")
    vocab = int(tokens.max()) + 1
    model = build_model(condition, vocab, seed).to(device).train()
    optimizer = make_optimizer(condition, model)
    schedule = warmup(optimizer, condition.warmup_steps)
    generator = torch.Generator().manual_seed(seed)
    bins = torch.tensor(PUSH_BINS) if spread_bins else None
    recorder = PushRecorder(model, bins=bins) if push_every else None
    start = time.time()
    for step in range(steps + 1):
        if save_every and step % save_every == 0:
            save_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path(save_dir, name, seed, step))
        if step % eval_every == 0:
            row = {"part": part, "condition": name, "seed": seed, "step": step}
            write_row(out, {**row, **evaluate(model, test_ids)})
            click.echo(f"{name} seed {seed} step {step} {time.time() - start:.0f}s", err=True)
        if step == steps:
            break
        batch = sample_batch(tokens, generator, condition.batch, condition.window).to(device)
        optimizer.zero_grad()
        loss = accumulate(model, batch, micro_batch, recorder)
        if not loss.isfinite():
            # MPS can fail a command buffer and return NaN, so stop and let a person look.
            raise click.ClickException(f"{name} seed {seed}: loss {loss.item()} at step {step}")
        if recorder:
            recorder.before_step()  # before the clip, which scales every gradient alike
        nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        optimizer.step()
        if schedule:
            schedule.step()
        if recorder:
            recorder.after_step()
            if (step + 1) % push_every == 0:
                row = {"part": push_part, "condition": name, "seed": seed, "step": step + 1}
                write_row(out, {**row, "steps": push_every, "layers": recorder.row()})


@click.group()
def cli():
    """Train small models, or measure GPT-2 small, and record where the neurons rest."""


@cli.command("train")
@click.option("--condition", "names", multiple=True, type=click.Choice(sorted(CONDITIONS)))
@click.option("--seed", "seeds", multiple=True, type=int, default=(0,))
@click.option("--steps", type=int, default=20_000, show_default=True)
@click.option("--eval-every", type=int, default=1000, show_default=True)
@click.option("--corpus", type=click.Path(path_type=Path), default=Path("corpus.jsonl"))
@click.option("--cache", type=click.Path(path_type=Path), required=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--part", default="training", show_default=True, help="The label of the rows.")
@click.option(
    "--push-every",
    type=int,
    default=0,
    show_default=True,
    help="Steps in each row of the push on the rest. 0 records no push.",
)
@click.option("--push-part", default="push", show_default=True, help="The label of the push rows.")
@click.option(
    "--spread-bins",
    is_flag=True,
    help="Also split the push rows' spread term by the bins of h in PUSH_BINS.",
)
@click.option("--save-every", type=int, default=0, show_default=True, help="0 saves no weights.")
@click.option("--save-dir", type=click.Path(path_type=Path), default=None)
@click.option(
    "--micro-batch",
    type=int,
    default=0,
    show_default=True,
    help="Windows in each forward pass, with the gradient accumulated. 0 is the whole batch.",
)
def train_command(
    names,
    seeds,
    steps,
    eval_every,
    corpus,
    cache,
    device,
    out,
    part,
    push_every,
    push_part,
    spread_bins,
    save_every,
    save_dir,
    micro_batch,
):
    """Train each condition with each seed, and append the rows to ``--out``.

    Args:
        names: Condition names to run, or empty for all in ``CONDITIONS``.
        seeds: Random seeds to run per condition.
        steps: Total optimization steps per run.
        eval_every: Evaluation interval in steps.
        corpus: Path to the scan corpus JSONL file.
        cache: Path for loading or saving cached training tokens.
        device: Compute device name or ``"auto"``.
        out: Output JSONL path for evaluation and push rows.
        part: Row ``part`` label for evaluation records.
        push_every: Step interval for push rows, or ``0`` to skip.
        push_part: Row ``part`` label for push records.
        spread_bins: If true, split the push spread term by ``PUSH_BINS``.
        save_every: Checkpoint interval in steps, or ``0`` to skip.
        save_dir: Directory for checkpoints, or ``None``.
        micro_batch: Forward-pass chunk size in windows, or ``0`` for full batch.
    """
    if save_every and save_dir is None:
        raise click.UsageError("--save-every needs --save-dir")
    if spread_bins and not push_every:
        raise click.UsageError("--spread-bins needs --push-every")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    tokens = training_tokens(tokenizer, corpus, cache)
    split = load_split(tokenizer, corpus, DEFAULT_SAMPLE_TOKENS, DEFAULT_SAMPLE_SEED)
    click.echo(f"{len(tokens)} training tokens", err=True)
    test_ids = split.test[:EVAL_WINDOWS]
    for seed in seeds:
        for name in names or sorted(CONDITIONS):
            device_ = resolve_device(device)
            train(
                name,
                seed,
                steps,
                eval_every,
                tokens,
                test_ids,
                device_,
                out,
                part,
                push_every,
                push_part,
                save_every,
                save_dir,
                spread_bins,
                micro_batch,
            )


@cli.command()
@click.option("--corpus", type=click.Path(path_type=Path), default=Path("corpus.jsonl"))
@click.option("--device", default="auto", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def gpt2(corpus, device, out):
    """Append the resting statistics of GPT-2 small, trained and at random init, to ``--out``.

    Args:
        corpus: Path to the scan corpus JSONL file.
        device: Compute device name or ``"auto"``.
        out: Output JSONL path for GPT-2 resting rows.
    """
    device = resolve_device(device)
    runner = _load(GPT2, device, torch.float32, None, None)
    split = load_split(runner.tokenizer, corpus, DEFAULT_SAMPLE_TOKENS, DEFAULT_SAMPLE_SEED)
    fresh = random_init_runner(GPT2, runner.tokenizer, 0, device)
    for name, model in (("trained", runner), ("random_init", fresh)):
        for layer in range(model.n_layers):
            x = read_mlp_inputs(model, split.test, layer).float()
            row = {"part": "gpt2_rest", "weights": name, "layer": layer}
            write_row(out, {**row, **_layer_stats(model.mlp(layer), x)})
        click.echo(f"{name} done", err=True)


if __name__ == "__main__":
    cli()
