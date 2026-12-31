"""Add a constant offset to the input of the final LayerNorm, and measure what it costs.

The loss pulls each MLP's mean output toward 0. The pull goes through the final
LayerNorm (papers/why-neurons-rest/README.md, *Where the push comes from*). One reading
is this. A constant that every token shares takes part of each token's norm. Then the
final LayerNorm divides by a larger norm, so it shrinks the parts that differ between
tokens, and the logits flatten. This script tests it on a trained model.

For each size of offset, the offset ``c`` is added in three ways:

- *full*: ``ln_f(x + c)``, what the model would compute.
- *shrink*: only the LayerNorm's scale changes. The output is ``x``'s, normalised by the
  standard deviation of ``x + c``.
- *shift*: only the direction changes. The output is ``x + c``'s, normalised by the
  standard deviation of ``x``.

Each of these runs with three offsets of the same norm:

- *mean*: along the mean of ``x`` over tokens, which the model already has.
- *mlp*: along the MLPs' mean output, summed over layers. The pull acts on it.
- *random*: one random direction, the same on every token.
- *per_token*: a different random direction on each token, so nothing is shared.

The size of an offset is its norm over the mean norm of ``x - mean(x)``, the part of
``x`` that differs between tokens. Each row has the loss and the mean entropy of the
next-token distribution. One JSON row per model, kind, direction and size goes to
``--out``. Each row also has the mean shrink: the LayerNorm's divisor without the offset
over the divisor with it.

The rows labelled ``ln_offset_slope`` have the derivative of the loss and the entropy as an
offset grows from 0, by autograd. To first order the full slope is the sum of the shrink
slope and the shift slope. So they show which route carries a pull on the mean output.

    uv run python scripts/ln_offset.py gpt2 --out offsets.jsonl
    uv run python scripts/ln_offset.py small --checkpoint run_seed0_step4000.pt --out offsets.jsonl
"""

from __future__ import annotations

import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).parent))

from default_on_poles import GPT2, load_split, write_row  # noqa: E402
from ln_offset_helpers import (  # noqa: E402, F401
    BATCH,
    DIRECTIONS,
    KINDS,
    ROUTES,
    Offset,
    _site_slope,
    layer_means,
    measure,
    offsets,
    readers,
    residual_stats,
    route_slopes,
)

from openinterpretability.corpora.corpus import DEFAULT_SAMPLE_SEED, DEFAULT_SAMPLE_TOKENS  # noqa: E402
from openinterpretability.harness.attention_kernels import exact_attention_grads

SIZES = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
SLOPE_DIRECTIONS = ("mean", "mlp", "random")
WINDOWS = 128  # test windows of 128 tokens, as the paper's evaluation


def run(model, name: str, ids: torch.Tensor, out: Path, sizes: bool = True) -> None:
    """Every kind, direction and size, on ``model``; append the rows to ``out``.

    Without ``sizes``, only the slopes.

    Args:
        model: Transformer language model to evaluate.
        name: Model label written to each output row.
        ids: Batched token ID tensor of evaluation windows.
        out: JSONL output file path.
        sizes: If ``True``, run the offset size sweep after computing slopes.
    """
    model.eval()
    mean, mlp_mean, spread = residual_stats(model, ids)
    means = {"mean": mean, "mlp": mlp_mean}
    cosine = float(torch.nn.functional.cosine_similarity(mean, mlp_mean, dim=0))
    base = measure(model, ids)
    click.echo(f"{name}: loss {base['loss']:.4f}, entropy {base['entropy']:.3f}", err=True)
    click.echo(
        f"  mean of x: norm {float(mean.norm()):.1f}; MLP mean output: norm "
        f"{float(mlp_mean.norm()):.1f}, cosine {cosine:.3f}; spread {spread:.1f}",
        err=True,
    )
    for row in slopes(model, name, ids, means, spread):
        write_row(out, row)
    for row in route_slopes(model, name, ids, spread):
        write_row(out, row)
    if sizes:
        sweep(model, name, ids, out, means, spread, base)


def sweep(model, name: str, ids: torch.Tensor, out: Path, means: dict, spread: float, base: dict):
    """The loss and entropy at each size of offset, for every kind and direction.

    Args:
        model: Transformer language model to evaluate.
        name: Model label written to each output row.
        ids: Batched token ID tensor of evaluation windows.
        out: JSONL output file path.
        means: Measured ``"mean"`` and ``"mlp"`` residual vectors.
        spread: Mean deviation norm used to scale relative offset sizes.
        base: Baseline loss and entropy metrics with zero offset.
    """
    device = next(model.parameters()).device
    norm = model.transformer.ln_f
    mean, mlp_mean = means["mean"], means["mlp"]
    cosine = float(torch.nn.functional.cosine_similarity(mean, mlp_mean, dim=0))
    tokens = BATCH * ids.shape[1]
    for kind in KINDS:
        for direction in DIRECTIONS:
            for size in SIZES:
                c = offsets(direction, means, size * spread, tokens).to(device) if size else None
                model.transformer.ln_f = wrapped = Offset(norm, kind, c)
                got = measure(model, ids)
                model.transformer.ln_f = norm
                got["shrink"] = (
                    sum(wrapped.shrinks) / len(wrapped.shrinks) if c is not None else 1.0
                )
                row = {
                    "part": "ln_offset",
                    "model": name,
                    "kind": kind,
                    "direction": direction,
                    "size": size,
                    "mean_norm": float(mean.norm()),
                    "mlp_norm": float(mlp_mean.norm()),
                    "mean_mlp_cosine": cosine,
                    "spread": spread,
                    **got,
                    "loss_change": got["loss"] - base["loss"],
                    "entropy_change": got["entropy"] - base["entropy"],
                }
                write_row(out, row)
            click.echo(f"  {kind} {direction} done", err=True)


def slopes(  # long-function: one pass
    model, name: str, ids: torch.Tensor, means: dict, spread: float
) -> list[dict]:
    """d(loss)/dε and d(entropy)/dε at ε = 0, for an offset ε × spread along each direction.

    Args:
        model: Transformer language model to evaluate.
        name: Model label written to each output row.
        ids: Batched token ID tensor of evaluation windows.
        means: Measured ``"mean"`` and ``"mlp"`` residual vectors.
        spread: Mean deviation norm used to scale the unit offset.
    """
    device = next(model.parameters()).device
    norm = model.transformer.ln_f
    for p in model.parameters():
        p.requires_grad_(False)
    rows = []
    for direction in SLOPE_DIRECTIONS:
        unit = offsets(direction, means, spread, 0).to(device)
        for kind in KINDS:
            eps = torch.zeros((), device=device, requires_grad=True)
            d_loss = d_entropy = 0.0
            count = 0
            for batch in ids.split(BATCH):
                batch = batch.to(device)
                with exact_attention_grads(device):
                    # A new graph each batch.
                    model.transformer.ln_f = Offset(norm, kind, unit * eps)
                    logp = model(batch).logits[:, :-1].float().log_softmax(-1)
                    target = batch[:, 1:]
                    loss = -logp.gather(-1, target.unsqueeze(-1)).sum()
                    entropy = -(logp.exp() * logp).sum()
                    g_loss = torch.autograd.grad(loss, eps, retain_graph=True)[0]
                    g_entropy = torch.autograd.grad(entropy, eps)[0]
                d_loss, d_entropy = d_loss + float(g_loss), d_entropy + float(g_entropy)
                count += target.numel()
            model.transformer.ln_f = norm
            rows.append(
                {
                    "part": "ln_offset_slope",
                    "model": name,
                    "kind": kind,
                    "direction": direction,
                    "loss_slope": d_loss / count,
                    "entropy_slope": d_entropy / count,
                    "spread": spread,
                }
            )
        click.echo(f"  slopes along {direction} done", err=True)
    for p in model.parameters():
        p.requires_grad_(True)
    return rows


def test_windows(tokenizer, corpus: Path) -> torch.Tensor:
    """The paper's evaluation windows: :data:`WINDOWS` test windows of the corpus sample.

    Args:
        tokenizer: Tokenizer used to encode the corpus split.
        corpus: JSONL corpus file path.
    """
    split = load_split(tokenizer, corpus, DEFAULT_SAMPLE_TOKENS, DEFAULT_SAMPLE_SEED)
    return split.test[:WINDOWS]


@click.group()
def cli():
    """Measure what a constant offset at the final LayerNorm costs."""


@cli.command()
@click.option("--corpus", type=click.Path(path_type=Path), default=Path("corpus.jsonl"))
@click.option("--device", default="cpu", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def gpt2(corpus, device, out):
    """GPT-2 small.

    Args:
        corpus: JSONL corpus file path.
        device: PyTorch device string for model execution.
        out: JSONL output file path.
    """
    from transformers import AutoTokenizer, GPT2LMHeadModel

    tokenizer = AutoTokenizer.from_pretrained(GPT2)
    model = GPT2LMHeadModel.from_pretrained(GPT2).to(device)
    run(model, "gpt2", test_windows(tokenizer, corpus), out)


@cli.command()
@click.option("--checkpoint", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--slopes-only", is_flag=True, help="Skip the sweep over offset sizes.")
@click.option("--condition", default="gelu", show_default=True)
@click.option("--corpus", type=click.Path(path_type=Path), default=Path("corpus.jsonl"))
@click.option("--device", default="cpu", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def small(checkpoint, slopes_only, condition, corpus, device, out):
    """A small model saved by ``train_resting.py train --save-every``.

    Args:
        checkpoint: Path to the saved PyTorch checkpoint.
        slopes_only: If ``True``, skip the offset size sweep.
        condition: Training condition key from ``CONDITIONS``.
        corpus: JSONL corpus file path.
        device: PyTorch device string for model execution.
        out: JSONL output file path.
    """
    from train_resting import CONDITIONS, TOKENIZER, build_model
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    state = torch.load(checkpoint, map_location="cpu")
    vocab = state["transformer.wte.weight"].shape[0]  # training sets it from its tokens
    model = build_model(CONDITIONS[condition], vocab, 0)
    model.load_state_dict(state)
    run(
        model.to(device),
        f"small_{condition}_{checkpoint.stem}",
        test_windows(tokenizer, corpus),
        out,
        sizes=not slopes_only,
    )


@cli.command()
@click.option(
    "--checkpoint", "checkpoints", multiple=True, type=click.Path(path_type=Path, exists=True)
)
@click.option("--condition", default="gelu", show_default=True)
@click.option("--cache", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--corpus", type=click.Path(path_type=Path), default=Path("corpus.jsonl"))
@click.option("--out", type=click.Path(path_type=Path), required=True)
def frequency(checkpoints, condition, cache, corpus, out):
    """Which tokens the shift route favours, for each small model.

    The shift adds the MLPs' mean output to every token at ``ln_f``. That changes the
    logits by the unembedding of its normalised direction. Each row correlates that change
    with the log frequency of each token in the training text (``--cache``). It also
    correlates it with the log of the model's mean predicted probability.

    Args:
        checkpoints: Checkpoint paths to evaluate.
        condition: Training condition key from ``CONDITIONS``.
        cache: Path to the cached training token IDs tensor.
        corpus: JSONL corpus file path.
        out: JSONL output file path.
    """
    from train_resting import CONDITIONS, TOKENIZER, build_model
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    ids = test_windows(tokenizer, corpus)
    counts = None
    for checkpoint in checkpoints:
        state = torch.load(checkpoint, map_location="cpu")
        model = build_model(CONDITIONS[condition], state["transformer.wte.weight"].shape[0], 0)
        model.load_state_dict(state)
        model.eval()
        if counts is None:
            counts = torch.bincount(torch.load(cache), minlength=model.lm_head.weight.shape[0])
        write_row(
            out,
            {
                "model": f"small_{condition}_{checkpoint.stem}",
                **shift_bias(model, ids, counts, tokenizer),
            },
        )


@torch.no_grad()
def shift_bias(model, ids: torch.Tensor, counts: torch.Tensor, tokenizer) -> dict:
    """The logit change of the shift along the MLPs' mean output, against token frequency.

    Args:
        model: Transformer language model to inspect.
        ids: Batched token ID tensor of evaluation windows.
        counts: Training token frequency counts over the vocabulary.
        tokenizer: Tokenizer used to decode top favored and disfavored tokens.
    """
    _, mlp_mean, _ = residual_stats(model, ids)
    norm = model.transformer.ln_f
    seen, logits = [], []
    hook = norm.register_forward_pre_hook(
        lambda _m, a: seen.append(a[0].reshape(-1, a[0].shape[-1]))
    )
    for batch in ids.split(BATCH):
        logits.append(model(batch).logits[:, :-1].reshape(-1, counts.shape[0]))
    hook.remove()
    sigma = (torch.cat(seen).var(-1, unbiased=False) + norm.eps).sqrt().mean()
    unit = mlp_mean / mlp_mean.norm()
    bias = model.lm_head.weight @ (norm.weight * (unit - unit.mean()) / sigma)
    predicted = torch.cat(logits).softmax(-1).mean(0)
    corr = lambda a, b: float(torch.corrcoef(torch.stack([a, b]))[0, 1])  # noqa: E731
    return {
        "part": "ln_offset_frequency",
        "corr_log_frequency": corr(bias, (counts.float() + 1).log()),
        "corr_log_predicted": corr(bias, predicted.log()),
        "favoured": [tokenizer.decode([i]) for i in bias.topk(12).indices.tolist()],
        "disfavoured": [tokenizer.decode([i]) for i in (-bias).topk(12).indices.tolist()],
    }


if __name__ == "__main__":
    cli()
