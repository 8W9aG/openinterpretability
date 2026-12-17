"""Train skip transcoders for one model's MLPs, as a learned-basis baseline.

This is for a model with no public dictionary, such as Qwen2.5-0.5B, the registry's
default model. The sizes and the MLP sites come from the model, through
``harness/hooks.py``, so any architecture that the harness reads can train. Each
transcoder (``topk_transcoder.py``) reads its layer's MLP input (``mlp_in``). It
reconstructs the MLP's output with a linear skip term (Paulo, Shabalin & Belrose,
2025, arXiv:2501.18823). It trains with a top-k activation and an AuxK loss against
dead latents (Gao et al., 2024, arXiv:2406.04093). Then it becomes a JumpReLU with one
threshold per latent, chosen on held-out text (#13671). Each latent first fires as often
as it fires under top-k. Then all thresholds get the one scale that gives the highest
explained variance (``TopKTranscoder.thresholds_for``). Llama Scope used one threshold
for all latents, matched to the top-k's L0. In Pythia-70m that lost up to 2.35
explained variance. A layer that loses more than ``MAX_EV_DROP`` explained variance in
the conversion gets no weights, and the run exits with an error (#13657). A JumpReLU latent's
activation depends only on its own pre-activation, which the harness needs
(``Dictionary.feature``).

The data is ``NeelNanda/pile-10k`` without the scan corpus's documents, so no scanned
text was trained on. One forward pass feeds every layer's transcoder. Each layer's
weights go to ``<out>/layer_<layer>.safetensors`` in the layout
``openinterpretability.harness.dictionaries`` reads. Training statistics, with the
device's name and the wall time, go to ``<out>/layer_<layer>.json``.

On a GPU (#6042): ``--tf32`` (on by default) lets the transcoders' float32 products use
TF32. Pass ``--no-tf32`` to reproduce ``qwen2.5-0.5b-transcoders``. ``--dtype bfloat16``
loads a large model in half the memory; the transcoders and their Adam states stay in
float32. ``<out>/checkpoint.pt`` is written every ``--checkpoint-every`` forward passes,
and ``--resume <out>/checkpoint.pt`` continues from it (``train_transcoders_helpers.py``).

    uv run python scripts/train_transcoders.py --layers 2,12,21 --tokens 3000000 \\
        --out exchange/qwen-transcoders-pilot
"""

from __future__ import annotations

import json
import random
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import click
import torch
from topk_transcoder import TopKTranscoder
from train_transcoders_helpers import (
    HYPERPARAMETERS,
    Progress,
    device_name,
    load_checkpoint,
    save_checkpoint,
    set_tf32,
)

PILE = ("NeelNanda/pile-10k", "127bfedcd5047750df5ccf3a12979a47bfa0bafa")
PILE_FILE = "data/train-00000-of-00001-4746b8785c874cc7.parquet"
PREFIX_CHARS = 200  # a scan document is matched to its pile-10k row by its first characters
VALIDATION_DOCS = 100
# A layer whose held-out JumpReLU explained variance is more than this below its top-k
# explained variance gets no weights (#13657). With one threshold for all latents,
# Pythia-70m lost up to 2.35. With a threshold per latent, it loses at most 0.04 (#13671).
MAX_EV_DROP = 0.25


def training_texts(scan_corpus: Path) -> tuple[list[str], list[str], int]:
    """Return pile-10k's documents outside the scan corpus, as training and validation sets.

    Also returns how many scan documents were left out.

    Args:
        scan_corpus: JSONL file of scan documents to exclude from training.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(PILE[0], PILE_FILE, repo_type="dataset", revision=PILE[1])
    texts = pq.read_table(path).column("text").to_pylist()
    lines = scan_corpus.read_text(encoding="utf-8").splitlines()
    scanned = {json.loads(line)["text"][:PREFIX_CHARS] for line in lines if line.strip()}
    kept = [t for t in texts if t[:PREFIX_CHARS] not in scanned]
    return kept[:-VALIDATION_DOCS], kept[-VALIDATION_DOCS:], len(texts) - len(kept)


def sequences(tokenizer, texts: list[str], seq_len: int, seed: int) -> list[list[int]]:
    """Every document cut into pieces of at most ``seq_len`` tokens, in a seeded order.

    Args:
        tokenizer: Model tokenizer that maps text strings to token IDs.
        texts: Document strings to tokenize and split.
        seq_len: Maximum token count per output sequence.
        seed: Random seed for shuffling the split sequences.
    """
    pieces = []
    for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]:
        pieces += [ids[i : i + seq_len] for i in range(0, len(ids), seq_len)]
    pieces = [p for p in pieces if len(p) >= 32]
    random.Random(seed).shuffle(pieces)
    return pieces


class _Stop(Exception):
    """Signal to stop the forward pass after the last target layer."""

    pass


@torch.no_grad()
def mlp_io(  # long-function: nested hook docstrings
    runner, rows: list[list[int]], layers: list[int]
) -> dict[int, tuple]:
    """Each layer's MLP input and output on CPU, ``[T, d]``, skipping each row's first token.

    Args:
        runner: Model runner that exposes target MLP hooks.
        rows: Token ID sequences to pass through the model.
        layers: Layer indices to record inputs and outputs from.
    """
    width = max(map(len, rows))
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    mask = torch.zeros(len(rows), width, dtype=torch.bool)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r)
        mask[i, : len(r)] = True
    keep = mask.clone()
    keep[:, 0] = False  # the attention sink; the harness's fit leaves it out too
    keep = keep.to(runner.device)
    seen: dict[int, list] = {layer: [] for layer in layers}
    last = max(layers)

    def read(layer):
        """Return a pre-hook that records MLP inputs for ``layer``.

        Args:
            layer: Layer index to record inputs from.
        """
        return lambda _m, args: seen[layer].append(args[0][keep].float().cpu())

    def write(layer):
        """Return a forward hook that records MLP outputs for ``layer``.

        Args:
            layer: Layer index to record outputs from.
        """

        def hook(_m, _a, out):
            """Record the MLP output and stop at the last layer.

            Args:
                _m: Hooked module, unused.
                _a: Positional module inputs, unused.
                out: Module output tensor to record.
            """
            seen[layer].append(out[keep].float().cpu())
            if layer == last:
                raise _Stop

        return hook

    handles = []
    for layer in layers:
        handles.append(runner.mlp(layer).register_forward_pre_hook(read(layer)))
        handles.append(runner.mlp_write(layer).register_forward_hook(write(layer)))
    model_kwargs: dict[str, object] = {
        "input_ids": ids.to(runner.device),
        "attention_mask": mask.to(runner.device),
    }
    if hasattr(getattr(runner.model, "config", None), "use_cache"):
        model_kwargs["use_cache"] = False
    try:
        with suppress(_Stop):
            runner.model(**model_kwargs)
    finally:
        for h in handles:
            h.remove()
    return {layer: (seen[layer][0], seen[layer][1]) for layer in layers}


@click.command()
@click.option("--model", "model_name", default="Qwen/Qwen2.5-0.5B", show_default=True)
@click.option("--revision", default=None, help="Model commit (default: the latest).")
@click.option("--layers", required=True, help="Comma-separated layers, or 'all'.")
@click.option("--tokens", type=int, default=None, help="Training tokens (default: all).")
@click.option("--width", type=int, default=16384, show_default=True)
@click.option("--k", type=int, default=32, show_default=True)
@click.option("--k-aux", type=int, default=256, show_default=True)
@click.option("--aux-coef", type=float, default=1 / 32, show_default=True)
@click.option("--dead-after", type=int, default=2_000_000, show_default=True)
@click.option("--seq-len", type=int, default=1024, show_default=True)
@click.option("--forward-rows", type=int, default=16, show_default=True)
@click.option("--batch", type=int, default=4096, show_default=True)
@click.option("--lr", type=float, default=2e-4, show_default=True)
@click.option("--seed", type=int, default=0, show_default=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--dtype", type=click.Choice(["float32", "bfloat16"]), default="float32",
              show_default=True, help="The model's dtype; transcoders stay float32.")  # fmt: skip
@click.option("--tf32/--no-tf32", default=True, show_default=True,
              help="On CUDA, TF32 float32 products. --no-tf32 reproduces past runs.")  # fmt: skip
@click.option("--checkpoint-every", type=click.IntRange(min=1), default=100, show_default=True,
              help="Forward passes between writes of <out>/checkpoint.pt.")  # fmt: skip
@click.option("--resume", type=click.Path(exists=True, path_type=Path), default=None,
              help="A checkpoint.pt to continue from, with the same settings.")  # fmt: skip
@click.option("--scan-corpus", type=click.Path(exists=True, path_type=Path), default="corpus.jsonl")
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(**options):
    """Train the transcoders and write each layer's weights and statistics.

    Args:
        **options: Click option values used to populate ``Settings``.
    """
    from openinterpretability.cli import _load_runner

    cfg = Settings(**options)
    torch.manual_seed(cfg.seed)
    runner = _load_runner(cfg.model_name, cfg.device, cfg.dtype, cfg.revision)
    train_texts, valid_texts, excluded = training_texts(cfg.scan_corpus)
    click.echo(f"{len(train_texts)} training documents; {excluded} scan documents left out")
    rows = sequences(runner.tokenizer, train_texts, cfg.seq_len, cfg.seed)
    valid_rows = sequences(runner.tokenizer, valid_texts, cfg.seq_len, cfg.seed)
    run(runner, cfg, rows, valid_rows, excluded)


def run(runner, cfg: Settings, rows, valid_rows, excluded: int) -> None:
    """Train on ``rows``, then choose the thresholds and write every layer.

    Args:
        runner: Model runner that exposes the MLP hooks.
        cfg: Training configuration settings.
        rows: Shuffled token ID sequences for training.
        valid_rows: Held-out token ID sequences for the thresholds and the evaluation.
        excluded: Count of scan documents left out of the training data.
    """
    cfg.out.mkdir(parents=True, exist_ok=True)
    runner.model.requires_grad_(False)
    tf32 = set_tf32(cfg.tf32, runner.device)
    layers = range(runner.n_layers) if cfg.layers == "all" else map(int, cfg.layers.split(","))
    layers = list(layers)
    total = sum(len(r) - 1 for r in rows)
    budget = min(cfg.tokens or total, total)
    click.echo(f"{total:,} training tokens available; training on {budget:,}")

    # One token through the hooks gives each layer's MLP input and output widths.
    sizes = mlp_io(runner, [rows[0][:2]], layers)
    gen = torch.Generator().manual_seed(cfg.seed)
    tcs = {
        layer: TopKTranscoder(x.shape[-1], y.shape[-1], cfg.width, cfg.k, cfg.k_aux, gen)
        for layer, (x, y) in sizes.items()
    }
    tcs = {layer: tc.to(runner.device) for layer, tc in tcs.items()}
    progress = train(runner, cfg, tcs, rows, budget)
    run_info = {"device_name": device_name(runner.device), "wall_seconds": progress.seconds,
                "dtype": cfg.dtype, "tf32": tf32}  # fmt: skip
    # Held-out text: choose each threshold on half of it, evaluate on the other half.
    io = mlp_io(runner, valid_rows[: 2 * cfg.forward_rows], layers)
    failed = [
        layer for layer in layers
        if not export_layer(cfg, layer, tcs[layer], io.pop(layer), excluded, progress.seen,
                            run_info)
    ]  # fmt: skip
    click.echo(f"Wrote {cfg.out}")
    if failed:
        raise click.ClickException(
            f"JumpReLU conversion lost more than {MAX_EV_DROP} explained variance in layers "
            f"{', '.join(map(str, failed))}: no weights written for them (see layer_<n>.json)"
        )


@dataclass(frozen=True)
class Settings:
    """``main``'s options."""

    model_name: str
    revision: str | None
    layers: str
    tokens: int | None
    width: int
    k: int
    k_aux: int
    aux_coef: float
    dead_after: int
    seq_len: int
    forward_rows: int
    batch: int
    lr: float
    seed: int
    device: str
    dtype: str
    tf32: bool
    checkpoint_every: int
    resume: Path | None
    scan_corpus: Path
    out: Path


def lr_at(step: int, lr: float, steps: int) -> float:
    """Return the learning rate at ``step``.

    It warms up linearly over the first 10% of steps (at most 500). Then it is flat. Then
    it decays linearly to zero over the last 20%.

    Args:
        step: Zero-based optimizer step index.
        lr: Peak learning rate after warmup.
        steps: Total optimizer steps planned for training.
    """
    warmup, decay_from = min(500, steps // 10), int(steps * 0.8)
    if step < warmup:
        return lr * (step + 1) / warmup
    if step >= decay_from:
        return lr * max(0.0, (steps - step) / max(1, steps - decay_from))
    return lr


def train(runner, cfg: Settings, tcs: dict, rows, budget: int) -> Progress:
    """Train on one pass over ``rows``, up to ``budget`` tokens, from ``cfg.resume`` if set.

    Each forward pass feeds every layer's transcoder. A checkpoint is written every
    ``cfg.checkpoint_every`` passes and at the end. Returns the final progress.

    Args:
        runner: Model runner that feeds MLP activations.
        cfg: Training configuration settings.
        tcs: Mapping from layer index to ``TopKTranscoder``.
        rows: Shuffled token ID sequences for training.
        budget: Maximum number of training tokens to process.
    """
    opts = {layer: torch.optim.Adam(tc.parameters(), lr=cfg.lr) for layer, tc in tcs.items()}
    progress = Progress() if cfg.resume is None else load_checkpoint(cfg, tcs, opts)
    if cfg.resume is not None:
        click.echo(f"resumed at {progress.seen:,} tokens from {cfg.resume}")
    steps, name = budget // cfg.batch, device_name(runner.device)
    # Shift the clock back by earlier sessions' wall time so seconds stay cumulative.
    start = time.time() - progress.seconds
    with (cfg.out / "train.jsonl").open("w" if cfg.resume is None else "a") as log:
        for i in range(progress.row, len(rows), cfg.forward_rows):
            if progress.seen >= budget:
                break
            io = mlp_io(runner, rows[i : i + cfg.forward_rows], list(tcs))
            n_tokens = next(iter(io.values()))[0].shape[0]
            order = torch.randperm(n_tokens, device=runner.device)
            seconds = round(time.time() - start, 1)
            for layer, tc in tcs.items():
                result = train_layer(
                    cfg, tc, opts[layer], io.pop(layer), order, progress.step, steps
                )
                row = {"step": progress.step, "layer": layer, "tokens": progress.seen,
                       "fvu": round(result["fvu"], 4), "dead": round(result["dead"], 4),
                       "seconds": seconds, "device_name": name}  # fmt: skip
                log.write(json.dumps(row) + "\n")
            progress.step += n_tokens // cfg.batch
            progress.seen += n_tokens
            progress.row = i + cfg.forward_rows
            progress.seconds = time.time() - start
            log.flush()
            if (i // cfg.forward_rows + 1) % cfg.checkpoint_every == 0:
                save_checkpoint(cfg, tcs, opts, progress)
            if (i // cfg.forward_rows) % 20 == 0:
                rate = progress.seen / max(progress.seconds, 1e-9)
                eta = (budget - progress.seen) / max(rate, 1) / 3600
                click.echo(f"{progress.seen:,}/{budget:,} tokens, "
                           f"{rate:,.0f} tok/s, ~{eta:.1f} h left")  # fmt: skip
    save_checkpoint(cfg, tcs, opts, progress)
    return progress


def train_layer(cfg: Settings, tc, opt, io, order, step: int, steps: int) -> dict:
    """Run optimizer steps for one layer on one pass and return the last batch's loss terms.

    Args:
        cfg: Training configuration settings.
        tc: Target ``TopKTranscoder`` for this layer.
        opt: Adam optimizer for ``tc``.
        io: Pair of raw MLP input and output tensors.
        order: Permutation indices that shuffle tokens in the pass.
        step: Starting global optimizer step index.
        steps: Total optimizer steps planned for training.
    """
    x, y = io
    device = tc.w_enc.device
    x, y = x.to(device), y.to(device)
    if float(tc.scale_in) == 0:  # average norm sqrt(d), from the first batch
        tc.scale_in.fill_(x.shape[-1] ** 0.5 / float(x.norm(dim=-1).mean()))
        tc.scale_out.fill_(y.shape[-1] ** 0.5 / float(y.norm(dim=-1).mean()))
    x, y = x[order] * tc.scale_in, y[order] * tc.scale_out
    batch = cfg.batch
    for b, s in enumerate(range(0, x.shape[0] - batch + 1, batch)):
        for group in opt.param_groups:
            group["lr"] = lr_at(step + b, cfg.lr, steps)
        result = tc.loss(x[s : s + batch], y[s : s + batch], cfg.dead_after, cfg.aux_coef)
        result["loss"].backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        tc.renorm()
    return result


def threshold_stats(threshold: torch.Tensor, scale: float) -> dict:
    """The JumpReLU thresholds' rule, scale, median and maximum, for the statistics JSON.

    Args:
        threshold: Each latent's JumpReLU threshold ``[n]``.
        scale: The scale that ``TopKTranscoder.thresholds_for`` chose.
    """
    return {
        "rule": "per-latent top-k firing rate, times one scale",
        "scale": scale,
        "median": round(float(threshold.median()), 4),
        "max": round(float(threshold.max()), 4),
    }


def export_layer(  # noqa: PLR0913 (one argument per part of the statistics)
    cfg: Settings, layer: int, tc, io, excluded: int, seen: int, run_info: dict
) -> bool:
    """Choose the JumpReLU thresholds, evaluate on held-out tokens, and write the weights.

    The statistics are always written. The weights are written only when the JumpReLU
    loses at most ``MAX_EV_DROP`` explained variance against top-k. Return whether they
    were written.

    Args:
        cfg: Training configuration settings.
        layer: Target layer index for export.
        tc: Trained ``TopKTranscoder`` for ``layer``.
        io: Held-out pair of raw MLP input and output tensors.
        excluded: Count of scan documents left out of training data.
        seen: Total training tokens processed before export.
        run_info: The device's name, the training's wall time, the dtype and TF32.
    """
    from safetensors.torch import save_file

    x, y = io
    device = tc.w_enc.device
    x, y = x.to(device) * tc.scale_in, y.to(device) * tc.scale_out
    half = x.shape[0] // 2
    threshold, scale = tc.thresholds_for(x[:half], y[:half])
    stats = {
        "model": cfg.model_name,
        "revision": cfg.revision,
        "layer": layer,
        "input_site": "mlp_in",
        "data": {
            "dataset": PILE[0],
            "revision": PILE[1],
            "excluded_scan_docs": excluded,
            "validation_docs": VALIDATION_DOCS,
        },  # fmt: skip
        "tokens": seen,
        **{key: getattr(cfg, key) for key in HYPERPARAMETERS},
        **run_info,
        "threshold": threshold_stats(threshold, scale),
        "held_out_tokens": x.shape[0] - half,
        "topk": tc.evaluate(x[half:], y[half:], None),
        "jumprelu": tc.evaluate(x[half:], y[half:], threshold),
    }
    drop = stats["topk"]["explained_variance"] - stats["jumprelu"]["explained_variance"]
    stats["ev_drop"] = round(drop, 4)
    ok = drop <= MAX_EV_DROP
    weights = cfg.out / f"layer_{layer}.safetensors"
    if ok:
        save_file({k_: v.cpu() for k_, v in tc.export(threshold).items()}, weights)
    else:
        weights.unlink(missing_ok=True)  # an earlier run's weights must not stay
    (cfg.out / f"layer_{layer}.json").write_text(json.dumps(stats, indent=2) + "\n")
    lost = "" if ok else f"  lost {drop:.4f} EV: NO WEIGHTS WRITTEN"
    click.echo(f"L{layer}: top-k {stats['topk']}  JumpReLU {stats['jumprelu']}{lost}")
    return ok


if __name__ == "__main__":
    main()
