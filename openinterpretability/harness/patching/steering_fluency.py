"""Fluency of the steering samples' continuations, and the prompting baseline's prompt.

A continuation's fluency is its mean log-probability per token under the unsteered
model, given the neutral prompt alone (#5070). So "off-distribution at 4×" is measured,
not stated. The prompting baseline's text is scored without its prefix too, so that its
score is comparable with the clamped texts' scores.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from openinterpretability.core.analysis.steering import SteeringFluency
from openinterpretability.harness.hooks import NeuronHookRunner

PROMPTING_TEMPLATE = "Write text that does this: {effect}\n\n{prompt}"
"""The prompting baseline's prompt (#5070). ``effect`` is the hypothesis's output effect,
and ``prompt`` is one neutral prompt."""


@torch.no_grad()
def continuation_fluency(
    runner: NeuronHookRunner,
    prompts: Sequence[list[int]],
    continuations: Sequence[list[int]],
) -> list[float | None]:
    """Return each continuation's mean log-probability per token under the unsteered model.

    The model reads the prompt, then the continuation, with no intervention. The score is
    the mean of log p(token | the tokens before it) over the continuation's tokens, in
    nats. A higher score is more fluent. It is at most 0. Rows of the same length run as
    one batch, so no row needs padding.

    Args:
        runner: Model runner holding the model.
        prompts: Each row's prompt token ids. Each list has at least one token.
        continuations: Each row's continuation token ids, in the order of ``prompts``.

    Returns:
        One score per row, in the order of ``prompts``. ``None`` for a continuation with
        no tokens.
    """
    scores: list[float | None] = [None] * len(prompts)
    by_length: dict[int, list[int]] = {}
    for i, (prompt, continuation) in enumerate(zip(prompts, continuations, strict=True)):
        if continuation:
            by_length.setdefault(len(prompt) + len(continuation), []).append(i)
    for rows in by_length.values():
        batch = torch.tensor([prompts[i] + continuations[i] for i in rows], device=runner.device)
        logits = runner.forward({"input_ids": batch, "attention_mask": torch.ones_like(batch)})
        log_probs = logits.float().log_softmax(-1)
        for b, i in enumerate(rows):
            start, n = len(prompts[i]), len(continuations[i])
            # The logits at position t predict the token at position t + 1.
            predicted = log_probs[b, start - 1 : start - 1 + n]
            token = batch[b, start : start + n, None]
            scores[i] = predicted.gather(-1, token).mean().item()
    return scores


def mean_fluency(scores: Sequence[float | None]) -> float | None:
    """Return the mean of the scores that are not ``None``, or ``None`` if there are none.

    Args:
        scores: Fluency scores, with ``None`` for a continuation that has no tokens.

    Returns:
        The mean of the scores, or ``None`` when every score is ``None``.

    Example:
        >>> mean_fluency([-1.0, None, -3.0]), mean_fluency([None])
        (-2.0, None)
    """
    scored = [s for s in scores if s is not None]
    return sum(scored) / len(scored) if scored else None


def steering_fluency(
    runner: NeuronHookRunner,
    encoded: Sequence[list[int]],
    own: Sequence[list[int]],
    control: Sequence[list[int]],
    prompted: Sequence[list[int]],
) -> SteeringFluency:
    """Score every steering continuation, and average each condition over the prompts.

    Every continuation is scored given its neutral prompt alone, with or without a
    prefix.

    Args:
        runner: Model runner holding the model.
        encoded: Each neutral prompt's token ids.
        own: The unit's continuations, prompt by prompt. Each prompt has a baseline row,
            an ablated row, then one row per multiple.
        control: The control's continuations, prompt by prompt, one row per multiple.
        prompted: The prompting baseline's continuations, one per prompt, or none.

    Returns:
        The mean fluency of each condition.
    """
    per_prompt, k = len(own) // len(encoded), len(control) // len(encoded)
    scores = continuation_fluency(
        runner,
        [ids for ids in encoded for _ in range(per_prompt)]
        + [ids for ids in encoded for _ in range(k)]
        + list(encoded[: len(prompted)]),
        [*own, *control, *prompted],
    )
    mine, controls = scores[: len(own)], scores[len(own) : len(own) + len(control)]
    return SteeringFluency(
        baseline=mean_fluency(mine[0::per_prompt]),
        ablated=mean_fluency(mine[1::per_prompt]),
        clamped=[mean_fluency(mine[2 + j :: per_prompt]) for j in range(k)],
        control=[mean_fluency(controls[j::k]) for j in range(k)],
        prompted=mean_fluency(scores[len(own) + len(control) :]),
    )
