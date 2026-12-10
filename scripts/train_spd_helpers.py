"""Settings, losses, evaluation, and export helpers for ``train_spd.py``.

This module holds the settings dataclass, learning-rate schedules, batch iterator,
loss computation, checkpointing, held-out evaluation, and latent export helpers.
"""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import click
import torch
import torch.nn.functional as F
from spd_losses import (
    faithfulness,
    first_kept,
    importance_loss,
    kl,
    lower_leaky,
    output_loss,
    projected,
    stochastic_masks,
    upper_leaky,
)
from spd_model import Decomposer, latent_pairs, load_parts, site_label
from train_transcoders import sequences, training_texts


@dataclass(frozen=True)
class Settings:
    """``main``'s options."""

    model_name: str
    revision: str | None
    layers: str
    matrices: str
    components: int
    d_gate: int
    gate: str
    init: str
    steps: int
    batch_rows: int
    seq_len: int
    lr: float
    faith_warmup_steps: int
    coeff_faith: float
    coeff_stoch: float
    coeff_layerwise: float
    coeff_ci_masked: float
    coeff_ci_output: float
    coeff_imp: float
    center: bool
    p_start: float
    p_end: float
    p_anneal: float
    imp_beta: float
    imp_eps: float
    leaky_alpha: float
    grad_clip: float
    gate_grad_clip: float
    eval_every: int
    alive_rows: int
    seed: int
    device: str
    scan_corpus: Path
    out: Path
    resume: Path | None
    lr_schedule: str = "cosine"  # or "constant" (#4104)


PATHS = ("scan_corpus", "out", "resume")  # left out of the exported settings


def cosine_lr(step: int, steps: int, lr: float, final_frac: float = 0.1) -> float:
    """Cosine decay from ``lr`` to ``lr·final_frac``.

    Args:
        step: Current optimization step index.
        steps: Total optimization steps in the schedule.
        lr: Initial learning rate at step 0.
        final_frac: Minimum learning rate fraction at the end of decay.
    """
    progress = min(step / max(1, steps - 1), 1.0)
    return lr * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * progress)))


def lr_at(cfg, step: int) -> float:
    """The learning rate at ``step``: ``--lr`` itself, or its cosine decay (#4104).

    Args:
        cfg: The run's settings: ``lr``, ``lr_schedule`` and ``steps``.
        step: The step.

    Returns:
        The learning rate.

    >>> from types import SimpleNamespace
    >>> lr_at(SimpleNamespace(lr=1.0, lr_schedule="constant", steps=10), 9)
    1.0
    """
    if cfg.lr_schedule == "constant":
        return cfg.lr
    return cosine_lr(step, cfg.steps, cfg.lr)


def batches(rows: list[list[int]], cfg: Settings, device):
    """Endless ``[batch_rows, seq_len]`` batches, reshuffled each pass.

    Args:
        rows: Training token sequences, each of length ``cfg.seq_len``.
        cfg: Training run settings providing batch size and random seed.
        device: Target compute device for yielded batch tensors.
    """
    rng = random.Random(cfg.seed)
    while True:
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in range(0, len(order) - cfg.batch_rows + 1, cfg.batch_rows):
            yield torch.tensor([rows[j] for j in order[i : i + cfg.batch_rows]], device=device)


def losses(dec: Decomposer, cfg: Settings, ids: torch.Tensor, step: int) -> dict:
    """The six SPD losses on one batch, and the importance loss's exponent ``p``.

    Args:
        dec: Parameter decomposer under training.
        cfg: Training run settings controlling annealing and loss hyperparameters.
        ids: Batch of token IDs of shape ``[batch_rows, seq_len]``.
        step: Current optimization step for annealing ``p`` and layer selection.
    """
    target, hidden, inner, logits = dec.importance(ids)
    lower = {site: lower_leaky(z, cfg.leaky_alpha) for site, z in logits.items()}
    upper = {site: upper_leaky(z, cfg.leaky_alpha) for site, z in logits.items()}
    progress = min(1.0, step / (cfg.p_anneal * cfg.steps))
    p = cfg.p_start + (cfg.p_end - cfg.p_start) * progress
    every = {site: stochastic_masks(g) for site, g in lower.items()}
    no_delta = first_kept(torch.zeros(ids.shape, device=ids.device), 1.0)
    at_ci = {site: (first_kept(g, 1.0), no_delta) for site, g in lower.items()}
    one = random.Random(cfg.seed * 1_000_003 + step).choice(dec.sites)
    return {
        "faith": faithfulness(dec.parts),
        "imp": importance_loss(upper, p, cfg.imp_beta, cfg.imp_eps),
        "stoch": kl(dec.logits(ids, every), target),
        "layerwise": kl(dec.logits(ids, {one: stochastic_masks(lower[one])}), target),
        "ci_masked": kl(dec.logits(ids, at_ci), target),
        "ci_output": output_loss(dec.parts, hidden, inner, lower, dec.acts),
        "p": p,
    }


def save_checkpoint(cfg: Settings, step: int, parts: dict) -> None:
    """Write ``<out>/checkpoint.pt``. An interrupted write leaves the last one whole.

    Args:
        cfg: Training run settings providing output directory and hyperparameters.
        step: Current optimization step recorded in the checkpoint.
        parts: Mapping from site key to subcomponent state dict.
    """
    settings = {k: v for k, v in asdict(cfg).items() if k not in PATHS}
    tmp = cfg.out / "checkpoint.pt.tmp"
    torch.save({"step": step, "parts": parts, "settings": settings}, tmp)
    os.replace(tmp, cfg.out / "checkpoint.pt")


def first_step(dec: Decomposer, cfg: Settings) -> int:
    """Load ``cfg.resume``, or fit the subcomponents to the weights; the step to start at.

    A resumed run starts with a new optimizer, which clears Adam's moment estimates.

    Args:
        dec: Parameter decomposer to load or warm up.
        cfg: Training run settings specifying resume path and warmup steps.
    """
    if cfg.resume is not None:
        state = torch.load(cfg.resume, map_location=dec.runner.device)
        saved = load_parts(state["parts"])
        for site, part in dec.parts.items():
            part.load_state_dict(saved[site])
        click.echo(f"resumed from step {state['step']} of {cfg.resume}")
        return state["step"] + 1
    components = dec.parameters("components")
    warm = torch.optim.AdamW(components, lr=1e-3, weight_decay=0.0)
    for _ in range(cfg.faith_warmup_steps):
        warm.zero_grad()
        faithfulness(dec.parts).backward()
        warm.step()
    click.echo(f"faithfulness warmup: {float(faithfulness(dec.parts).detach()):.3g}")
    return 0


@torch.no_grad()
def evaluate(dec: Decomposer, ids: torch.Tensor) -> dict:  # long-function: nested docstrings
    """Fit on held-out pieces, leaving out each piece's first position.

    ``kl_ci``: every site at its causal importances, no delta. ``ce_unrecovered``: the
    share of the loss rise from zero-ablating the decomposed projections (to their bias)
    that the CI-masked model keeps. ``explained_variance`` and ``l0`` are per site: one
    site's output from the model's own inputs, as the harness measures it. This measures
    an input projection's output after the activation function.

    Args:
        dec: Parameter decomposer to evaluate.
        ids: Held-out token IDs of shape ``[batch, seq_len]``.
    """
    target, hidden, inner, logits = dec.importance(ids)
    ci = {site: z.clamp(0, 1) for site, z in logits.items()}
    zero = torch.zeros(ids.shape, device=ids.device)

    def ci_masks(site):
        """Return causal-importance masks for ``site``, keeping position 0 unmasked.

        Args:
            site: Decomposed site key ``(layer, matrix)``.
        """
        return first_kept(ci[site], 1.0), first_kept(zero, 1.0)

    def ablated(site):
        """Return zero-ablation masks for ``site``, keeping position 0 unmasked.

        Args:
            site: Decomposed site key ``(layer, matrix)``.
        """
        return first_kept(torch.zeros_like(ci[site]), 1.0), first_kept(zero, 1.0)

    masked = dec.logits(ids, {site: ci_masks(site) for site in dec.sites})
    none = dec.logits(ids, {site: ablated(site) for site in dec.sites})

    def ce(logits_):
        """Return mean cross-entropy loss over non-sink tokens in ``logits_``.

        Args:
            logits_: Logits tensor of shape ``[batch, seq_len, vocab]``.
        """
        return float(F.cross_entropy(logits_[:, 1:-1].flatten(0, 1), ids[:, 2:].flatten()))

    ce_target, ce_ci, ce_zero = ce(target), ce(masked), ce(none)
    variance, l0 = {}, {}
    for site, part in dec.parts.items():
        y, y_hat = projected(part, hidden[site][:, 1:], inner[site][:, 1:], ci[site][:, 1:],
                             dec.acts.get(site))  # fmt: skip
        spread = (y - y.mean((0, 1))).pow(2).sum()
        variance[site_label(site)] = round(1 - float((y - y_hat).pow(2).sum() / spread), 4)
        l0[site_label(site)] = round(float((ci[site][:, 1:] > 0).float().sum(-1).mean()), 1)
    return {
        "kl_ci": round(float(kl(masked, target)), 5),
        "ce_target": round(ce_target, 4),
        "ce_ci": round(ce_ci, 4),
        "ce_unrecovered": round((ce_ci - ce_target) / (ce_zero - ce_target), 4),
        "explained_variance": variance,
        "l0": l0,
    }


@torch.no_grad()
def alive(dec: Decomposer, cfg: Settings, ids: torch.Tensor) -> dict[int, torch.Tensor]:
    """Per site, the subcomponents with a causal importance above 0 on some token of ``ids``.

    Args:
        dec: Parameter decomposer whose gate activations to scan.
        cfg: Training run settings providing component count and batch size.
        ids: Held-out token IDs of shape ``[rows, seq_len]``.
    """
    fired = {site: torch.zeros(cfg.components, dtype=torch.bool, device=ids.device)
             for site in dec.sites}  # fmt: skip
    for i in range(0, ids.shape[0], cfg.batch_rows):
        *_, logits = dec.importance(ids[i : i + cfg.batch_rows])
        for site, z in logits.items():
            fired[site] |= (z[:, 1:] > 0).flatten(0, 1).any(0)
    return {site: f.nonzero().squeeze(-1) for site, f in fired.items()}


@torch.no_grad()
def export(dec: Decomposer, cfg: Settings, alive_ids: torch.Tensor, stats: dict) -> None:
    """Write each site's alive subcomponents as latent pairs, with its statistics.

    A down projection goes to ``layer_<layer>``, an input projection to ``layer_<layer>.up``.

    Args:
        dec: Trained parameter decomposer to export.
        cfg: Training run settings providing output directory and component count.
        alive_ids: Token IDs identifying alive subcomponents.
        stats: Run metadata and final evaluation metrics written beside each site.
    """
    from safetensors.torch import save_file

    kept = alive(dec, cfg, alive_ids)
    for site, part in dec.parts.items():
        keep, label = kept[site], site_label(site)
        save_file(latent_pairs(part, keep), cfg.out / f"layer_{label}.safetensors")
        layer_stats = {
            **stats,
            "layer": site[0],
            "input_site": "mlp_hidden" if site[1] == "down" else "mlp_in",
            "alive": len(keep),
            "alive_tokens": int(alive_ids[:, 1:].numel()),
            "subcomponents": keep.tolist(),
            "explained_variance": stats["final"]["explained_variance"][label],
            "l0": stats["final"]["l0"][label],
        }
        (cfg.out / f"layer_{label}.json").write_text(json.dumps(layer_stats, indent=2) + "\n")
        click.echo(f"L{label}: {len(keep)} of {cfg.components} subcomponents alive")


def pieces(tokenizer, cfg: Settings) -> tuple[list, list, int]:
    """Training and held-out pieces of ``seq_len`` tokens, and the scan documents left out.

    Args:
        tokenizer: Hugging Face tokenizer for encoding corpus documents.
        cfg: Training run settings specifying corpus path, sequence length, and seed.
    """
    train_texts, valid_texts, excluded = training_texts(cfg.scan_corpus)
    rows, valid = (
        [r for r in sequences(tokenizer, texts, cfg.seq_len, cfg.seed) if len(r) == cfg.seq_len]
        for texts in (train_texts, valid_texts)
    )
    click.echo(f"{len(rows):,} training pieces of {cfg.seq_len} tokens; "
               f"{len(valid)} held out; {excluded} scan documents left out")  # fmt: skip
    return rows, valid, excluded
