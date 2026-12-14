"""A port of ROTATE's channel search (arXiv 2604.06005), for ``rotate_channels.py`` (#5871).

The functions are a port of ``rotate/pursuit.py`` of github.com/AsafAvr/rotating-neurons.
The source is commit 052ff6a8f3c5f86fcd3ab1fe9155553fef3ceb8f, under the MIT licence.
Copyright (c) 2026 Asaf Avrahamy, Yoav Gur-Arieh, Mor Geva. The port keeps the objective,
the Householder reflection, the candidate pick, the token mask and the paper's defaults.
It removes the logs, the mixed precision and the subtraction ablation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class PursuitConfig:
    """ROTATE's hyperparameters. The defaults are the paper's values for Gemma."""

    num_channels: int = 50
    max_steps: int = 10_000
    learning_rate: float = 8e-4
    warmup_steps: int = 100
    weight_decay: float = 0.01
    kurtosis_lambda: float = 0.3
    faithfulness_lambda: float = 1.0
    init_scale: float = 1.0
    checkpoint_every: int = 100
    mask_std_threshold: float = 4.0
    mask_small_skew_eps: float = 10.0
    masked_token_weight: float = 1e-2
    convergence_window: int = 100
    convergence_std: float = 1e-4
    convergence_min_steps: int = 2000


def kurtosis(x: torch.Tensor, axis: int = -1) -> torch.Tensor:
    """The excess kurtosis along ``axis``, from population moments. It is differentiable.

    Args:
        x: The values.
        axis: The axis to reduce.

    Examples:
        >>> round(float(kurtosis(torch.tensor([1.0, -1.0, 1.0, -1.0]))), 4)
        -2.0
    """
    centred = x - x.mean(dim=axis, keepdim=True)
    std = x.std(dim=axis, keepdim=True, unbiased=False).clamp(min=1e-8)
    return (centred**4).mean(dim=axis) / std.squeeze(axis) ** 4 - 3


def signed_log(x: torch.Tensor) -> torch.Tensor:
    """``sign(x) * log(|x| + 1)``.

    Args:
        x: The values.

    Examples:
        >>> [round(v, 4) for v in signed_log(torch.tensor([0.0, -1.0])).tolist()]
        [0.0, -0.6931]
    """
    return torch.sign(x) * torch.log(x.abs() + 1)


def reflect(vecs: torch.Tensor, householder: torch.Tensor) -> torch.Tensor:
    """Each row of ``vecs`` reflected by ``I - 2 v vᵀ / |v|²`` with its own ``v``.

    Args:
        vecs: ``[n, d]`` weight vectors.
        householder: ``[n, d]`` reflection vectors.
    """
    proj = (vecs * householder).sum(1, keepdim=True)
    return vecs - 2.0 * proj * householder / (
        (householder * householder).sum(1, keepdim=True) + 1e-12
    )


def deweight_high_norm(
    unembed: torch.Tensor, percentile: float = 0.99, value: float = 1e-4
) -> torch.Tensor:
    """``[vocab]`` token weights: ``value`` for tokens whose row norm is above ``percentile``.

    Args:
        unembed: ``[vocab, d]`` projection to the vocabulary.
        percentile: The norm quantile above which a token is deweighted.
        value: The weight of a deweighted token. The others weigh 1.
    """
    norms = unembed.float().norm(dim=1).cpu()
    weights = torch.ones(len(norms))
    weights[norms > torch.quantile(norms, percentile)] = value
    return weights


def tail_mask(logits: torch.Tensor, threshold: float, small_skew: float) -> torch.Tensor:
    """The tokens of a channel's dominant tail: ``|z| > threshold`` on the side of the skew.

    Both tails count when ``|skew| <= small_skew``.

    Args:
        logits: ``[vocab]`` projection of one channel.
        threshold: The z-score beyond which a token is in the tail.
        small_skew: The skew at or below which both tails count.
    """
    z = (logits - logits.mean()) / logits.std(unbiased=False).clamp_min(1e-8)
    skew = float((z**3).mean())
    if abs(skew) <= small_skew:
        return z.abs() > threshold
    return z > threshold if skew > 0 else z < -threshold


def find_channel(vecs: torch.Tensor, unembed_t: torch.Tensor, weights: torch.Tensor,
                 cfg: PursuitConfig, generator: torch.Generator) -> torch.Tensor:  # fmt: skip
    """One ROTATE iteration: ``[n, d]`` channels, one reflection of each row of ``vecs``.

    The loss is ``-λk · signed_log(kurtosis(R w U ⊙ weights)) + λf · (1 − cos(w, R w))``.
    Each ``checkpoint_every`` steps, the candidate with the largest absolute kurtosis of
    its unweighted projection is kept.

    Args:
        vecs: ``[n, d]`` weight vectors, on the device of ``unembed_t``.
        unembed_t: ``[d, vocab]`` projection to the vocabulary.
        weights: ``[n, vocab]`` token weights of the kurtosis objective.
        cfg: The hyperparameters.
        generator: The seeded generator for the start reflections.
    """
    n, d = vecs.shape
    init = torch.randn(n, d, generator=generator) * cfg.init_scale
    householder = torch.nn.Parameter(init.to(vecs.device))
    optimiser = torch.optim.AdamW(
        [householder], lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    warmup = cfg.warmup_steps
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: s / warmup if s < warmup else 1.0
    )
    # Each neuron keeps its best candidate. The loop stops when every neuron has converged.
    norm = vecs.norm(dim=1)
    best = torch.zeros(n, device=vecs.device)
    channels = vecs.clone()
    window = torch.zeros(n, cfg.convergence_window, device=vecs.device)
    converged = torch.zeros(n, dtype=torch.bool, device=vecs.device)
    for step in range(cfg.max_steps):
        optimiser.zero_grad(set_to_none=True)
        rotated = reflect(vecs, householder)
        weighted = kurtosis((rotated @ unembed_t) * weights, axis=1)
        cos = (vecs * rotated).sum(1) / (norm * rotated.norm(dim=1) + 1e-8)
        losses = -cfg.kurtosis_lambda * signed_log(weighted) + cfg.faithfulness_lambda * (1 - cos)
        losses.mean().backward()
        optimiser.step()
        schedule.step()
        # Converged: the loss has been flat over the last window, after the minimum steps.
        window[:, step % cfg.convergence_window] = losses.detach()
        if step >= cfg.convergence_min_steps:
            converged |= window.std(dim=1, unbiased=False) < cfg.convergence_std
            if bool(converged.all()):
                break
        # Pick by the unweighted kurtosis, as the authors' code does, not by the loss.
        if step % cfg.checkpoint_every == 0:
            with torch.no_grad():
                score = kurtosis(rotated @ unembed_t, axis=1).abs()
                better = score > best
                best = torch.where(better, score, best)
                channels[better] = rotated.detach()[better]
    return channels


def find_channels(vecs: torch.Tensor, unembed: torch.Tensor, cfg: PursuitConfig,
                  seed: int = 0) -> torch.Tensor:  # fmt: skip
    """``[n, channels, d]``: ROTATE's channels of each row of ``vecs``, in the order found.

    After each channel, the tokens of its dominant tail get a small weight, so the next
    channel is pushed to another part of the vocabulary.

    Args:
        vecs: ``[n, d]`` weight vectors.
        unembed: ``[vocab, d]`` projection to the vocabulary.
        cfg: The hyperparameters.
        seed: The seed of the start reflections.
    """
    generator = torch.Generator().manual_seed(seed)
    unembed_t = unembed.float().T.contiguous()
    vecs = vecs.float().to(unembed_t.device)
    weights = deweight_high_norm(unembed).to(unembed_t.device).expand(len(vecs), -1).clone()
    found = []
    for _ in range(cfg.num_channels):
        channels = find_channel(vecs, unembed_t, weights, cfg, generator)
        with torch.no_grad():
            for i, channel in enumerate(channels):
                mask = tail_mask(
                    channel @ unembed_t, cfg.mask_std_threshold, cfg.mask_small_skew_eps
                )
                weights[i, mask] = cfg.masked_token_weight
        found.append(channels.cpu())
    return torch.stack(found, dim=1)
