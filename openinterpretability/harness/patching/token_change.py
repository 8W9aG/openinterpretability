"""TokenChange evidence for the proposer: the logits that move most when a unit is steered.

The design follows Gur-Arieh et al. (2025), ``docs/literature/output-centric-descriptions.md``
(#7334). The paper clamps the feature on 32 random prompts of 32 tokens, at a strength set
by a target next-token KL. Then it keeps the tokens whose mean logit rises and falls most.

Here the intervention is the offset of :mod:`openinterpretability.harness.patching.kl_steering`,
added at every position toward the unit, not a clamp. Its module docstring gives the
reason. The offset is calibrated on the same prompts to one KL target, toward the unit
only. The suppressed tokens are the bottom of the same change.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from openinterpretability.core.analysis.token_change import TokenChange
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.patching.kl_steering import (
    calibrate_offsets,
    offset_interventions,
)
from openinterpretability.harness.units import Unit

TOKEN_CHANGE_PROMPTS = 32
"""The number of corpus prompts, as in the paper."""
TOKEN_CHANGE_TOKENS = 32
"""The tokens in each prompt, as in the paper. Shorter texts are not used."""
TOKEN_CHANGE_KL = 0.5
"""The target next-token KL, in nats: the largest target of the output score (#3211)."""
TOKEN_CHANGE_TOP = 20
"""The number of promoted tokens and of suppressed tokens to keep, as the issue says."""


def change_prompts(
    runner: NeuronHookRunner,
    texts: Sequence[str],
    n: int = TOKEN_CHANGE_PROMPTS,
    length: int = TOKEN_CHANGE_TOKENS,
) -> list[list[int]]:
    """Return the token ids of the first ``length`` tokens of the first ``n`` long texts.

    A text with fewer than ``length`` tokens is skipped, so every prompt has the same length.

    Args:
        runner: The model, whose tokenizer encodes the texts.
        texts: Corpus texts, in the order to use them.
        n: The most prompts to return.
        length: The tokens in each prompt.

    Returns:
        Up to ``n`` lists of ``length`` token ids, in the order of ``texts``.

    Example:
        >>> from types import SimpleNamespace
        >>> tok = SimpleNamespace(encode=lambda t, add_special_tokens: [ord(c) for c in t])
        >>> change_prompts(SimpleNamespace(tokenizer=tok), ["a", "bcd", "efg"], n=1, length=2)
        [[98, 99]]
    """
    prompts: list[list[int]] = []
    for text in texts:
        ids = runner.tokenizer.encode(text, add_special_tokens=True)
        if len(ids) >= length:
            prompts.append(ids[:length])
            if len(prompts) == n:
                break
    return prompts


@torch.no_grad()
def mean_logit_change(
    runner: NeuronHookRunner, unit: Unit, prompts: Sequence[list[int]], offset: float
) -> torch.Tensor:
    """Return the change in each token's logit at ``offset``, averaged over every position.

    Args:
        runner: The model.
        unit: The unit to steer.
        prompts: Token ids of each prompt.
        offset: The offset toward the unit, in activation units.

    Returns:
        A ``[vocab]`` tensor of steered minus baseline logits, on the CPU.

    Raises:
        ValueError: The unit is a head, which has no direction to steer.
    """
    interventions = offset_interventions(runner, unit, torch.tensor([0.0, offset]))
    if interventions is None:
        raise ValueError(f"{type(unit).__name__} has no direction to steer along")
    total = None
    positions = 0
    for ids in prompts:
        # Row 0 is the baseline and row 1 is steered. Both are the same prompt: no padding.
        batch = torch.tensor([ids, ids], device=runner.device)
        with runner.hooks(**interventions):
            logits = runner.forward({"input_ids": batch, "attention_mask": torch.ones_like(batch)})
        change = (logits[1] - logits[0]).float().sum(0).cpu()
        total = change if total is None else total + change
        positions += len(ids)
    return total / positions


def token_change(
    runner: NeuronHookRunner,
    unit: Unit,
    scale: float,
    texts: Sequence[str],
    *,
    target_kl: float = TOKEN_CHANGE_KL,
    k: int = TOKEN_CHANGE_TOP,
) -> TokenChange | None:
    """Measure the unit's TokenChange tokens on the first long ``texts``.

    Args:
        runner: The model.
        unit: A neuron pole or a dictionary latent.
        scale: Where the offset search starts, the unit's top activation.
        texts: Corpus texts. The first long ones are the prompts.
        target_kl: The mean next-token KL that sets the offset.
        k: The number of promoted and of suppressed tokens.

    Returns:
        The tokens, their changes, the offset and its KL. ``None`` when no text has
        :data:`TOKEN_CHANGE_TOKENS` tokens.

    Raises:
        ValueError: The runner has no tokenizer, or the unit is a head.
    """
    if runner.tokenizer is None:
        raise ValueError("TokenChange needs a tokenizer")
    if offset_interventions(runner, unit, torch.zeros(1)) is None:
        raise ValueError(f"{type(unit).__name__} has no direction to steer along")
    prompts = change_prompts(runner, texts)
    if not prompts:
        return None
    # One target toward the unit: the paper's strength, set by the next-token KL.
    (offset,), (kl,) = calibrate_offsets(runner, unit, scale, prompts, [target_kl])
    change = mean_logit_change(runner, unit, prompts, offset)
    top = change.topk(k)
    bottom = (-change).topk(k)

    def words(ids: torch.Tensor) -> list[str]:
        """Decode each token id on its own.

        Args:
            ids: Vocabulary token ids.
        """
        return [runner.tokenizer.decode([i]) for i in ids.tolist()]

    return TokenChange(
        target_kl=target_kl,
        offset=offset,
        kl=kl,
        prompts=len(prompts),
        prompt_tokens=len(prompts[0]),
        promoted=words(top.indices),
        promoted_change=[round(float(v), 4) for v in top.values],
        suppressed=words(bottom.indices),
        suppressed_change=[round(float(-v), 4) for v in bottom.values],
    )
