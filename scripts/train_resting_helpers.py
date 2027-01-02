"""Model, batching, evaluation, and checkpoint helpers for ``train_resting.py``.

This module holds the model builder, token cache, batch sampler, evaluation hooks,
optimizer factory, gradient accumulator, and checkpoint path helper.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import click
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))

from gradient_routing import Router
from resting_conditions import (
    BATCH,
    N_HEAD,
    PYTHIA_ROTARY_BASE,
    PYTHIA_ROTARY_SHARE,
    SGD_MOMENTUM,
    TRAIN_WINDOW,
    Condition,
)
from resting_modules import (
    Activation,
    centre_norms,
    keeper,
    offset_stats,
    parallel_forward,
    rotary_hook,
)

from openinterpretability.cli.auditing.cli_evidence import read_corpus
from openinterpretability.harness.attention_kernels import exact_attention_grads

PILE_GLOB = "datasets--NeelNanda--pile-10k/snapshots/*/data/*.parquet"


def build_model(condition: Condition, vocab_size: int, seed: int):
    """Return a small GPT-2 with the condition's dropout, width and activation.

    Args:
        condition: Training condition defining architecture and activation settings.
        vocab_size: Tokenizer vocabulary size for the embedding table.
        seed: Random seed for initializing model weights.
    """
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(seed)
    config = GPT2Config(
        vocab_size=vocab_size,
        n_positions=condition.window,
        n_layer=condition.n_layer,
        n_embd=condition.n_embd,
        n_head=N_HEAD,
        n_inner=condition.n_embd * condition.mlp_ratio,
        resid_pdrop=condition.dropout,
        embd_pdrop=condition.dropout,
        attn_pdrop=condition.dropout,
    )
    model = GPT2LMHeadModel(config)
    learned_width = config.n_inner if condition.learned_rest else None
    for block in model.transformer.h:
        block.mlp.act = Activation(
            condition.activation,
            condition.fixed_rest,
            learned_width,
            condition.leaky_slope,
            condition.output_shift,
            condition.centre_output,
        )
        if condition.parallel:
            block.forward = types.MethodType(parallel_forward, block)
        if condition.positions == "rotary":
            dims = int(condition.n_embd // N_HEAD * PYTHIA_ROTARY_SHARE)
            block.attn.c_attn.register_forward_hook(rotary_hook(N_HEAD, dims, PYTHIA_ROTARY_BASE))
    if condition.positions == "rotary":  # no learned position vectors: zero and frozen
        nn.init.zeros_(model.transformer.wpe.weight)
        model.transformer.wpe.weight.requires_grad_(False)
    centre_norms(model, condition.centre_norms)
    if condition.route_tokens:
        Router(model, condition.route_layer, condition.route_neuron, condition.route_tokens,
               condition.route_exclusive)  # fmt: skip
    return model


def training_tokens(tokenizer, corpus: Path, cache: Path) -> torch.Tensor:
    """Return pile-10k's tokens as one vector, without the corpus sample's documents.

    Args:
        tokenizer: Hugging Face tokenizer for encoding texts.
        corpus: Path to the held-out scan corpus JSONL file.
        cache: Path for loading or saving cached token IDs.
    """
    if cache.exists():
        return torch.load(cache)
    import glob
    import os

    import pyarrow.parquet as pq

    hub = os.path.expanduser("~/.cache/huggingface/hub")
    path = glob.glob(f"{hub}/{PILE_GLOB}")[0]
    held_out, *_ = read_corpus(corpus)
    # Match the first 200 characters to exclude documents already in the scan corpus.
    prefixes = {text[:200] for text in held_out}
    texts = [t for t in pq.read_table(path, columns=["text"])["text"].to_pylist()]
    kept = [t for t in texts if t[:200] not in prefixes]
    click.echo(f"{len(kept)} of {len(texts)} documents kept for training", err=True)
    eos = tokenizer.eos_token_id
    ids: list[int] = []
    for row in tokenizer(kept, add_special_tokens=False)["input_ids"]:
        ids.extend(row)
        ids.append(eos)
    tokens = torch.tensor(ids)
    torch.save(tokens, cache)
    return tokens


def sample_batch(
    tokens: torch.Tensor, generator: torch.Generator, size: int = BATCH,
    window: int = TRAIN_WINDOW,
) -> torch.Tensor:  # fmt: skip
    """Return ``size`` random windows of the training tokens, each ``window`` tokens long.

    Args:
        tokens: Flat 1D tensor of training token IDs.
        generator: Random generator selecting batch start offsets.
        size: Number of windows in the returned batch.
        window: Token length of each sampled window.
    """
    starts = torch.randint(len(tokens) - window, (size,), generator=generator)
    return torch.stack([tokens[s : s + window] for s in starts.tolist()])


@torch.no_grad()
def evaluate(model, ids: torch.Tensor) -> dict:
    """Return the held-out loss and, per layer, where the neurons rest and why.

    Args:
        model: Model under evaluation.
        ids: Held-out token ID tensor of shape ``[windows, seq_len]``.
    """
    model.eval()
    inputs: dict[int, list[torch.Tensor]] = {i: [] for i in range(len(model.transformer.h))}
    # The residual stream at the input of each block's two LayerNorms, and each MLP's output,
    # for the offset measures of #3192.
    seen: dict[tuple[str, int], list[torch.Tensor]] = {}
    handles = []
    for i, block in enumerate(model.transformer.h):

        def record(_module, args, i=i):
            """Record the MLP input activations for block ``i``, skipping position 0.

            Args:
                _module: Hooked MLP module (unused).
                args: Positional inputs to the MLP forward pass.
                i: Transformer block index.
            """
            inputs[i].append(args[0][:, 1:].reshape(-1, args[0].shape[-1]).float().cpu())

        handles.append(block.mlp.register_forward_pre_hook(record))
        for key, module in (("ln_1", block.ln_1), ("ln_2", block.ln_2)):
            handles.append(module.register_forward_pre_hook(keeper(seen, key, i)))
        handles.append(block.mlp.register_forward_hook(keeper(seen, "mlp_out", i, output=True)))
    device = next(model.parameters()).device
    total = 0.0
    batches = ids.split(BATCH)
    for batch in batches:
        batch = batch.to(device)
        total += model(batch, labels=batch).loss.item()
    for handle in handles:
        handle.remove()
    blocks = enumerate(model.transformer.h)
    layers = [{**_layer_stats(block.mlp, torch.cat(inputs[i])), **offset_stats(seen, i)}
              for i, block in blocks]  # fmt: skip
    model.train()
    return {"loss": total / len(batches), "layers": layers}


def _layer_stats(mlp, x: torch.Tensor) -> dict:
    """Return one MLP's resting statistics on its inputs ``x``, ``[tokens, d_model]``.

    Args:
        mlp: Transformer block MLP module holding ``c_fc`` and ``act``.
        x: Residual-stream MLP inputs of shape ``[tokens, d_model]``.
    """
    weights = mlp.c_fc.weight.detach().float().cpu()  # Conv1D: [d_model, width]
    bias = mlp.c_fc.bias.detach().float().cpu()
    mean_input = x.mean(0)
    offset = mean_input @ weights
    h = x @ weights + bias
    cosine = nn.functional.cosine_similarity(weights.T, mean_input.unsqueeze(0), dim=1)
    projection = h - h.mean(0)
    learned = getattr(mlp.act, "learned_rest", None)
    return {
        "median_learned_rest": None if learned is None else learned.median().item(),
        "median_h": h.median(0).values.median().item(),
        "mean_h": h.mean(0).median().item(),
        "median_bias": bias.median().item(),
        "median_offset": offset.median().item(),
        "h_sd": h.std(0).median().item(),
        "skew": ((projection**3).mean(0) / projection.std(0) ** 3).median().item(),
        "share_below_zero": (h < 0).float().mean().item(),
        "cosine_to_mean_input": cosine.median().item(),
        "share_against_mean_input": (cosine < 0).float().mean().item(),
        "mean_input_share": (mean_input.norm() / x.norm(dim=1).mean()).item(),
    }


def make_optimizer(condition: Condition, model) -> torch.optim.Optimizer:
    """Return the condition's optimizer, with the learned rests in a group of their own.

    Args:
        condition: Training condition specifying optimizer type and learning rate.
        model: Model whose parameters the optimizer updates.
    """
    # At the base rate, Adam cannot move one parameter by much more than 1 in a short run.
    rests = [p for n, p in model.named_parameters() if n.endswith("learned_rest")]
    others = [p for n, p in model.named_parameters() if not n.endswith("learned_rest")]
    groups = [{"params": others}]
    if rests:
        groups.append({"params": rests, "lr": condition.learning_rate * condition.rest_lr_factor})
    lr, decay = condition.learning_rate, condition.weight_decay
    if condition.optimizer == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=SGD_MOMENTUM, weight_decay=decay)
    if condition.optimizer == "adamw":
        return torch.optim.AdamW(groups, lr=lr, betas=condition.adam_betas, weight_decay=decay)
    raise ValueError(f"unknown optimizer {condition.optimizer}")


def accumulate(model, batch: torch.Tensor, micro_batch: int = 0, recorder=None) -> torch.Tensor:
    """Add the gradient of the mean loss on ``batch`` to the model's gradients.

    The batch goes through the model in parts of ``micro_batch`` windows, so that a batch
    too large for the device's memory still trains (#6499). Each part's share of the
    windows weights its loss. So the gradient is the same as the whole batch's, except for
    rounding.

    Args:
        model: The model in training mode, whose gradients accumulate without zeroing.
        batch: The step's windows, ``[windows, tokens]``.
        micro_batch: The windows in each forward pass. 0 sends the whole batch at once.
        recorder: A ``PushRecorder``, which then adds up the push over the parts (#6806).

    Returns:
        The mean loss on the batch, with no graph.
    """
    total = torch.zeros((), device=batch.device)
    if recorder:
        recorder.start_parts()
    for part in batch.split(micro_batch or len(batch)):
        with exact_attention_grads(part.device):
            loss = model(part, labels=part).loss * (len(part) / len(batch))
            loss.backward()
        total += loss.detach()
        if recorder:
            recorder.add_part(len(part) / len(batch))
    if recorder:
        recorder.end_parts()
    return total


def checkpoint_path(save_dir: Path, name: str, seed: int, step: int | str) -> Path:
    """Return the file of one saved checkpoint of a training run. A ``step`` of "*" globs.

    Args:
        save_dir: Directory holding checkpoint files.
        name: Training condition name.
        seed: Training random seed.
        step: Step number or wildcard pattern for globbing.
    """
    return save_dir / f"{name}_seed{seed}_step{step}.pt"
