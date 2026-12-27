"""Distinguish retrospective neurons from lookahead (next-token preparing) neurons.

Two complementary measurements on native weights:

* :func:`output_token_projection` reads the neuron's output direction through the
  unembedding, to list the tokens that the pole directly promotes. This is a logit-lens
  approximation that skips the final norm.
* :func:`measure_lookahead` zero-ablates the pole on real prompts and compares the
  next-token distributions. A lookahead neuron's ablation moves probability mass
  in a concentrated way onto/off a small set of upcoming tokens. :func:`ablation_profile`
  does the same for any unit's ablation (an attention head is mean-ablated).
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F

from openinterpretability.core.schemas import LookaheadProfile, Pole
from openinterpretability.harness.hooks import Inputs, Intervention, NeuronHookRunner, ablate_pole


def output_token_projection(
    runner: NeuronHookRunner, layer: int, neuron_idx: int, pole: Pole, k: int = 10
) -> list[tuple[int, float]]:
    """Top-``k`` ``(token_id, score)`` pairs promoted by the pole through the direct path.

    Args:
        runner: Active model hook runner.
        layer: Zero-based transformer layer containing the neuron.
        neuron_idx: Coordinate of the MLP neuron within ``layer``.
        pole: Sign side (``"positive"`` or ``"negative"``) setting the projection sign.
        k: Maximum number of top-scoring vocabulary tokens to return.

    Returns:
        Up to ``k`` ``(token_id, score)`` pairs sorted by descending score.

    Examples:
        >>> from types import SimpleNamespace
        >>> emb = SimpleNamespace(weight=torch.tensor([[1.0, 0.0], [0.0, 2.0]]))
        >>> model = SimpleNamespace(get_output_embeddings=lambda: emb)
        >>> runner = SimpleNamespace(
        ...     model=model,
        ...     neuron_output_direction=lambda layer, idx: torch.tensor([0.5, 1.0]),
        ... )
        >>> output_token_projection(runner, 0, 0, "positive", k=2)
        [(1, 2.0), (0, 0.5)]
    """
    unembed = runner.model.get_output_embeddings().weight.detach()  # [vocab, d_model]
    direction = runner.neuron_output_direction(layer, neuron_idx).to(unembed.dtype)
    scores = unembed @ direction
    if pole == "negative":
        scores = -scores
    top = scores.topk(min(k, scores.numel()))
    indices, values = top.indices.tolist(), top.values.tolist()
    return [(indices[i], values[i]) for i in range(len(indices))]


def measure_lookahead(
    runner: NeuronHookRunner,
    prompts: Inputs,
    layer: int,
    neuron_idx: int,
    pole: Pole,
    **kwargs,
) -> LookaheadProfile:
    """Zero-ablate the pole on ``prompts``; see :func:`ablation_profile`.

    Args:
        runner: Active model hook runner.
        prompts: Text prompt, sequence of prompts, token-id tensor, or encoded mapping.
        layer: Zero-based transformer layer containing the neuron.
        neuron_idx: Coordinate of the MLP neuron within ``layer``.
        pole: Sign side (``"positive"`` or ``"negative"``) to zero-ablate.
        **kwargs: Threshold and top-k keyword options forwarded to :func:`ablation_profile`.

    Returns:
        :class:`LookaheadProfile` summarizing the zero-ablation effect on next-token predictions.

    Examples:
        >>> from types import SimpleNamespace
        >>> def run(enc, **kw):
        ...     return torch.tensor([[[0.0, 0.0]]]) if kw else torch.tensor([[[4.0, 0.0]]])
        >>> runner = SimpleNamespace(
        ...     encode=lambda p: {"input_ids": torch.tensor([[0]])},
        ...     run_with_interventions=run,
        ...     tokenizer=None,
        ... )
        >>> prof = measure_lookahead(runner, "hi", 0, 0, "positive", k=1)
        >>> (prof.is_lookahead, prof.target_upcoming_tokens)
        (True, ['0'])
    """
    return ablation_profile(
        runner, prompts, {"interventions": {layer: ablate_pole(neuron_idx, pole)}}, **kwargs
    )


@torch.no_grad()
def next_token_logprobs(runner: NeuronHookRunner, prompts: Inputs, **interventions) -> torch.Tensor:
    """Return the next-token log-probabilities at each non-padding position of ``prompts``.

    Args:
        runner: Active model hook runner.
        prompts: Text prompt, sequence of prompts, token-id tensor, or encoded mapping.
        **interventions: Keyword intervention mappings passed to ``run_with_interventions``.

    Returns:
        A float tensor with one row per non-padding position and one column per vocabulary
        token.

    Examples:
        >>> from types import SimpleNamespace
        >>> runner = SimpleNamespace(
        ...     encode=lambda p: {"input_ids": torch.tensor([[1, 2]])},
        ...     run_with_interventions=lambda enc, **kw: torch.zeros(1, 2, 2),
        ... )
        >>> tuple(next_token_logprobs(runner, "hi").shape)
        (2, 2)
    """
    encoded = runner.encode(prompts)
    mask = encoded.get("attention_mask", torch.ones_like(encoded["input_ids"])).bool()
    return F.log_softmax(runner.run_with_interventions(encoded, **interventions).float(), -1)[mask]


@torch.no_grad()
def next_token_shift(
    runner: NeuronHookRunner,
    prompts: Inputs,
    ablation: Mapping[str, Mapping[int, Intervention]],
    clean: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the next-token change that an ablation causes on ``prompts``.

    Args:
        runner: Active model hook runner.
        prompts: Text prompt, sequence of prompts, token-id tensor, or encoded mapping.
        ablation: Keyword intervention mappings passed to ``run_with_interventions``.
        clean: The :func:`next_token_logprobs` of ``prompts`` with no intervention, from an
            earlier call. With ``None``, this function runs the clean pass itself.

    Returns:
        Two tensors. The first is KL(clean || ablated), averaged over the non-padding
        positions and never below zero. The second has one value per vocabulary token. Each
        value is the clean probability minus the ablated probability, averaged over the same
        positions. A positive value means that the unit supports the token.

    Examples:
        >>> from types import SimpleNamespace
        >>> runner = SimpleNamespace(
        ...     encode=lambda p: {"input_ids": torch.tensor([[0]])},
        ...     run_with_interventions=lambda enc, **kw: torch.zeros(1, 1, 2),
        ... )
        >>> kl, shift = next_token_shift(runner, "hi", {})
        >>> (float(kl), shift.tolist())
        (0.0, [0.0, 0.0])
    """
    if clean is None:
        clean = next_token_logprobs(runner, prompts)
    ablated = next_token_logprobs(runner, prompts, **ablation)
    clean = clean.to(ablated.device)
    kl = F.kl_div(ablated, clean, log_target=True, reduction="batchmean").clamp(min=0.0)
    return kl, (clean.exp() - ablated.exp()).mean(dim=0)


@torch.no_grad()
def ablation_profile(
    runner: NeuronHookRunner,
    prompts: Inputs,
    ablation: Mapping[str, Mapping[int, Intervention]],
    *,
    k: int = 10,
    kl_threshold: float = 1e-3,
    concentration_threshold: float = 0.5,
) -> LookaheadProfile:
    """Ablate a unit on ``prompts`` and profile the effect on next-token predictions.

    ``ablation`` holds :meth:`NeuronHookRunner.run_with_interventions` keyword arguments
    (a unit's ``ablation()``). ``kl_divergence`` is KL(clean || ablated) averaged over
    non-padding positions. The unit is flagged as lookahead when two things are true.
    That KL is at least ``kl_threshold``. And the ``k`` tokens that lose the most
    probability hold at least ``concentration_threshold`` of all the probability that the
    ablation removes from tokens.

    Args:
        runner: Active model hook runner.
        prompts: Text prompt, sequence of prompts, token-id tensor, or encoded mapping.
        ablation: Keyword intervention mappings passed to ``run_with_interventions``.
        k: Number of top probability-losing tokens checked for concentration.
        kl_threshold: Minimum mean KL divergence required to flag a lookahead unit.
        concentration_threshold: Minimum share of the probability lost that the top ``k``
            tokens hold.

    Returns:
        :class:`LookaheadProfile` with lookahead flag, promoted tokens, and mean KL divergence.

    Examples:
        >>> from types import SimpleNamespace
        >>> runner = SimpleNamespace(
        ...     encode=lambda p: {"input_ids": torch.tensor([[0]])},
        ...     run_with_interventions=lambda enc, **kw: torch.zeros(1, 1, 2),
        ...     tokenizer=None,
        ... )
        >>> prof = ablation_profile(runner, "hi", {})
        >>> (prof.is_lookahead, prof.kl_divergence)
        (False, 0.0)
    """
    kl, prob_shift = next_token_shift(runner, prompts, ablation)
    # Divide by the probability lost, not by the absolute sum. Each distribution sums to 1,
    # so the probability lost equals the probability gained, and the absolute sum is twice
    # the loss. With that sum the share could never be above 0.5 (protocol 0.13, #15528).
    lost = prob_shift.clamp(min=0).sum()
    top = prob_shift.topk(min(k, prob_shift.numel()))
    concentration = float(top.values.clamp(min=0).sum() / lost) if lost > 0 else 0.0

    tokenizer = runner.tokenizer
    tokens = [
        tokenizer.decode([i]) if tokenizer is not None else str(i)
        for i, v in zip(top.indices.tolist(), top.values.tolist(), strict=True)
        if v > 0
    ]
    return LookaheadProfile(
        is_lookahead=float(kl) >= kl_threshold and concentration >= concentration_threshold,
        target_upcoming_tokens=tokens,
        kl_divergence=float(kl),
    )
