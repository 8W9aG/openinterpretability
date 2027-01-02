"""Test GPT-2's layer-11 neurons for the entropy-neuron mechanism (#13728).

Balogh (2026), *Darkness Visible*, names 27 "routing" neurons in GPT-2 Small's layer-11
MLP. Stolfo et al. (2024) find that some final-layer neurons act through the final
LayerNorm. They change the model's confidence, not which token wins
(docs/literature/confidence-regulation-neurons.md).

This script runs their test. Layer 11 is GPT-2's last layer, so after its MLP only the
final LayerNorm and the unembedding are left. The script reads, for each token, the
residual stream at the final LayerNorm's input and the MLP's post-GELU activations once.
Then it ablates one neuron at a time without running the model again:

- *total*: the ablated residual goes through the final LayerNorm, as in the model.
- *direct*: the LayerNorm divides by the clean token's standard deviation.

For each neuron, a row gives the change in next-token entropy and in loss, both ways.
It also gives the LayerNorm share ``1 - mean|direct| / mean|total|``. Mean ablation sets
the neuron to its mean activation over the sample. Each row also has the total change
under zero ablation, which the source uses.

Each row also has the neuron's share of output weight in the unembedding's bottom right
singular directions, measured two ways. *Raw* uses ``lm_head.weight`` as it is, as the
first screen on the literature page did. *Folded* uses the unembedding that the model
applies, as Stolfo et al. do. The final LayerNorm's gain is folded in, the unembedding
is centred over the vocabulary, and the output weights are centred over ``d_model``.

    uv run python scripts/entropy_neurons.py --out docs/analyses/darkness-visible-entropy.jsonl
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).parent))

from default_on_poles import GPT2  # noqa: E402
from default_on_poles_helpers import batched, load_split, write_row  # noqa: E402

from openinterpretability.cli import _load, resolve_device  # noqa: E402
from openinterpretability.corpora.corpus import DEFAULT_SAMPLE_SEED, DEFAULT_SAMPLE_TOKENS  # noqa: E402

LAYER = 11
NULL_DIRECTIONS = 12  # the unembedding's bottom right singular directions, as in the screen
RANDOM_NEURONS = 30
RANDOM_SEED = 0
WINDOWS = 200  # test windows of 128 tokens; each neuron costs three unembeddings per token

# The source's 27 neurons by tier (docs/literature/darkness-visible.md, table of neurons).
TIERS = {
    "core": (2123, 2910, 740, 1611, 2044),
    "differentiator": (2462, 2173, 1602, 1800, 2379, 1715, 611, 3066, 584, 2378),
    "specialist": (2921, 2709, 971, 2679, 737),
    "consensus": (2, 2361, 2460, 2928, 1831, 1245, 2600),
}
NULL_SPACE = (611, 2600, 2921, 2378, 3066)  # the raw screen's top six, less N2720
# Three controls that are not on the source's list. N2720 is in the raw screen's top six.
# N2870 and N1927 are in the folded screen's top eight.
SCREEN_CONTROL = (2720, 2870, 1927)


def layer_norm(x: torch.Tensor, weight, bias, eps: float, sigma=None) -> torch.Tensor:
    """Return the LayerNorm of ``x`` over its last dimension.

    Args:
        x: Input, ``[..., d_model]``.
        weight: The LayerNorm's gain, ``[d_model]``.
        bias: The LayerNorm's bias, ``[d_model]``.
        eps: The LayerNorm's epsilon.
        sigma: When given, the divisor to use, ``[..., 1]``. The divisor of ``x`` is used
            when it is ``None``.

    Returns:
        The normalised ``x``, same shape.
    """
    centred = x - x.mean(-1, keepdim=True)
    if sigma is None:
        sigma = divisor(x, eps)
    return centred / sigma * weight + bias


def divisor(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Return the LayerNorm's divisor of ``x``: ``sqrt(var + eps)``, shape ``[..., 1]``.

    Args:
        x: Input, ``[..., d_model]``.
        eps: The LayerNorm's epsilon.
    """
    return (x.var(-1, keepdim=True, unbiased=False) + eps).sqrt()


def entropy_and_loss(
    logits: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return each token's next-token entropy and loss, in nats.

    Args:
        logits: ``[tokens, vocab]``.
        labels: The next token's ID, ``[tokens]``.
    """
    logp = logits.log_softmax(-1)
    entropy = -(logp.exp() * logp).sum(-1)
    loss = -logp.gather(-1, labels[:, None])[:, 0]
    return entropy, loss


def null_share(w_out: torch.Tensor, w_u: torch.Tensor, k: int) -> torch.Tensor:
    """Return each neuron's share of output norm in ``w_u``'s bottom ``k`` singular directions.

    Args:
        w_out: The MLP's output weights, ``[d_mlp, d_model]``.
        w_u: The unembedding, ``[vocab, d_model]``.
        k: Number of bottom directions.

    Returns:
        ``[d_mlp]`` shares in ``[0, 1]``.
    """
    _, _, vh = torch.linalg.svd(w_u.detach().cpu().double(), full_matrices=False)
    bottom = vh[-k:].to(w_out.device, w_out.dtype)
    return (w_out @ bottom.T).norm(dim=1) / w_out.norm(dim=1)


def folded_null_share(
    w_out: torch.Tensor, w_u: torch.Tensor, gain: torch.Tensor, k: int
) -> torch.Tensor:
    """Return :func:`null_share` for the unembedding that follows the final LayerNorm.

    The LayerNorm centres its input and multiplies it by ``gain`` before ``w_u`` reads it.
    So the output weights are centred over ``d_model``, and ``w_u``'s columns are scaled
    by ``gain``. ``w_u`` is centred over the vocabulary, which changes no softmax.

    Args:
        w_out: The MLP's output weights, ``[d_mlp, d_model]``.
        w_u: The unembedding, ``[vocab, d_model]``.
        gain: The final LayerNorm's gain, ``[d_model]``.
        k: Number of bottom directions.
    """
    centred_out = w_out - w_out.mean(-1, keepdim=True)
    return null_share(centred_out, (w_u - w_u.mean(0)) * gain, k)


def ln_share(direct: float, total: float) -> float | None:
    """Return the share of an effect that goes through the LayerNorm: ``1 - direct/total``.

    Args:
        direct: Mean absolute effect with the divisor frozen.
        total: Mean absolute effect.

    Returns:
        The share, or ``None`` when the total effect is zero.
    """
    return None if total == 0 else 1 - direct / total


def chosen_neurons(width: int, seed: int, count: int) -> dict[int, str]:
    """Return ``{neuron: group}`` for every neuron the script measures.

    The groups are ``null_space``, ``screen_control``, a tier of the source's list, and
    ``random``: ``count`` neurons from the rest of the layer, drawn with ``seed``.

    Args:
        width: Number of neurons in the layer.
        seed: Seed for the random draw.
        count: Number of random neurons.
    """
    groups = {n: tier for tier, neurons in TIERS.items() for n in neurons}
    groups |= {n: "null_space" for n in NULL_SPACE}
    groups |= {n: "screen_control" for n in SCREEN_CONTROL}
    rest = sorted(set(range(width)) - set(groups))
    groups |= {n: "random" for n in random.Random(seed).sample(rest, count)}
    return groups


class Totals:
    """Running sums of one neuron's effects over the sample's tokens."""

    KEYS = ("d_entropy", "abs_d_entropy", "d_loss", "abs_d_loss")

    def __init__(self):
        """Start every sum at zero."""
        self.sums: dict[str, float] = {}

    def add(self, route: str, entropy: torch.Tensor, loss: torch.Tensor) -> None:
        """Add one batch's per-token changes for ``route``.

        Args:
            route: ``total``, ``direct`` or ``zero_total``.
            entropy: Change in entropy, ``[tokens]``.
            loss: Change in loss, ``[tokens]``.
        """
        values = (entropy.sum(), entropy.abs().sum(), loss.sum(), loss.abs().sum())
        for key, value in zip(self.KEYS, values, strict=True):
            name = f"{key}_{route}"
            self.sums[name] = self.sums.get(name, 0.0) + value.item()

    def means(self, tokens: int) -> dict[str, float]:
        """Return each sum over ``tokens``, and the LayerNorm shares.

        Args:
            tokens: Number of tokens summed.
        """
        row = {key: value / tokens for key, value in self.sums.items()}
        for key in ("abs_d_entropy", "abs_d_loss"):
            row[f"ln_share_{key.removeprefix('abs_d_')}"] = ln_share(
                row[f"{key}_direct"], row[f"{key}_total"]
            )
        return row


@torch.no_grad()
def read_batch(model, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the final LayerNorm's input, layer 11's post-GELU activations and the logits.

    Each has the window's last token left out, which has no label. Shapes are
    ``[tokens, d_model]``, ``[tokens, d_mlp]`` and ``[tokens, vocab]``.

    Args:
        model: GPT-2 as Hugging Face loads it.
        ids: Windowed token IDs, ``[windows, seq]``.
    """
    seen: dict[str, torch.Tensor] = {}
    hooks = [
        model.transformer.ln_f.register_forward_pre_hook(lambda _m, a: seen.__setitem__("x", a[0])),
        model.transformer.h[LAYER].mlp.c_proj.register_forward_pre_hook(
            lambda _m, a: seen.__setitem__("a", a[0])
        ),
    ]
    try:
        logits = model(ids).logits
    finally:
        for hook in hooks:
            hook.remove()
    flat = [t[:, :-1].reshape(-1, t.shape[-1]) for t in (seen["x"], seen["a"], logits)]
    return flat[0], flat[1], flat[2]


@torch.no_grad()
def measure(model, split_ids: torch.Tensor, groups: dict[int, str]) -> tuple[dict[int, dict], dict]:
    """Return each neuron's mean effects and a check row.

    Args:
        model: GPT-2 as Hugging Face loads it.
        split_ids: Windowed token IDs, ``[windows, seq]``.
        groups: ``{neuron: group}`` to measure.
    """
    ln = model.transformer.ln_f
    w_out = model.transformer.h[LAYER].mlp.c_proj.weight  # Conv1D: [d_mlp, d_model]
    w_u = model.lm_head.weight
    neurons = sorted(groups)
    mean_act = torch.zeros(w_out.shape[0], device=w_out.device)
    tokens = 0
    for ids in batched(split_ids):
        _, acts, _ = read_batch(model, ids.to(w_out.device))
        mean_act += acts.sum(0)
        tokens += acts.shape[0]
    mean_act /= tokens
    totals = {n: Totals() for n in neurons}
    worst = 0.0
    for ids in batched(split_ids):
        ids = ids.to(w_out.device)
        x, acts, logits = read_batch(model, ids)
        labels = ids[:, 1:].reshape(-1)
        sigma = divisor(x, ln.eps)
        clean = layer_norm(x, ln.weight, ln.bias, ln.eps) @ w_u.T
        worst = max(worst, (clean - logits).abs().max().item())
        entropy, loss = entropy_and_loss(clean, labels)
        for n in neurons:
            for route, target in (
                ("total", mean_act[n]),
                ("direct", mean_act[n]),
                ("zero_total", 0.0),
            ):
                moved = x + (target - acts[:, n])[:, None] * w_out[n]
                frozen = sigma if route == "direct" else None
                e, lo = entropy_and_loss(
                    layer_norm(moved, ln.weight, ln.bias, ln.eps, frozen) @ w_u.T, labels
                )
                totals[n].add(route, e - entropy, lo - loss)
    rows = {n: {"mean_act": mean_act[n].item(), **totals[n].means(tokens)} for n in neurons}
    return rows, {"tokens": tokens, "max_logit_error": worst}


@click.command()
@click.option(
    "--corpus", type=click.Path(path_type=Path), default=Path("corpus.jsonl"), show_default=True
)
@click.option("--max-tokens", type=int, default=DEFAULT_SAMPLE_TOKENS, show_default=True)
@click.option("--sample-seed", type=int, default=DEFAULT_SAMPLE_SEED, show_default=True)
@click.option("--windows", type=int, default=WINDOWS, show_default=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(corpus, max_tokens, sample_seed, windows, device, out):
    """Write one row per neuron: its effect on entropy and loss, total and direct.

    Args:
        corpus: Path to the JSONL corpus file.
        max_tokens: Maximum tokens to sample from the corpus.
        sample_seed: Seed for corpus token sampling.
        windows: Number of the split's test windows to use.
        device: Compute device name or ``"auto"``.
        out: Output JSONL path to append rows to.
    """
    # Both null-space shares go in each row, so the screen and the causal test compare.
    runner = _load(GPT2, resolve_device(device), torch.float32, None, None)
    model = runner.model.eval()
    split = load_split(runner.tokenizer, corpus, max_tokens, sample_seed)
    w_out = model.transformer.h[LAYER].mlp.c_proj.weight
    raw = null_share(w_out, model.lm_head.weight, NULL_DIRECTIONS)
    folded = folded_null_share(
        w_out, model.lm_head.weight, model.transformer.ln_f.weight, NULL_DIRECTIONS
    )
    groups = chosen_neurons(w_out.shape[0], RANDOM_SEED, RANDOM_NEURONS)
    # The first test windows only: each neuron costs three unembeddings per token.
    rows, check = measure(model, split.test[:windows], groups)
    meta = {
        "model": GPT2,
        "revision": runner.model_revision,
        "layer": LAYER,
        "sample": split.sample,
    }
    write_row(out, {**meta, "kind": "check", "windows": windows, **check})
    for n, row in rows.items():
        extra = {"null_share_raw": raw[n].item(), "null_share_folded": folded[n].item()}
        extra["out_norm"] = w_out[n].norm().item()
        write_row(out, {**meta, "kind": "neuron", "neuron": n, "group": groups[n], **extra, **row})
    click.echo(f"{len(rows)} neurons, {check['tokens']} tokens -> {out}", err=True)


if __name__ == "__main__":
    main()
