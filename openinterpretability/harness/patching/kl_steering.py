"""Texts steered to fixed next-token KLs, for the output score (#3211).

The design follows Gur-Arieh et al. (2025), ``docs/literature/output-centric-descriptions.md``.
For each signed target KL, a search finds the offset that gives that mean next-token KL
on three short prompts. Then each prompt is continued greedily at each offset. Two sizes
in two signs on three prompts give 12 texts.

The intervention adds a signed offset to the unit's activation at every position. It is
not a clamp to a fixed value. At offset 0 the model is the baseline, so the KL is 0 there
and grows with the size of the offset. A clamp changes a neuron that is already active
even at strength 0. The sign + is toward the pole, and − is away from it. For a latent,
the offset times its decoder direction is added to the dictionary's output site.

The KL is KL(baseline ‖ steered) of the next token after the last prompt token, averaged
over the prompts. A head has no single direction to add, so heads get no texts.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from openinterpretability.core.analysis.steering import KLSteeredSet, KLSteeredTexts
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.patching.steering import MAX_NEW_TOKENS, _continue
from openinterpretability.harness.units import FeatureUnit, NeuronUnit, Unit

OUTPUT_PROMPTS = ("I think", "We", "The")
"""Three short neutral prompts. The paper's own prompts are in a figure we could not read."""
TARGET_KLS = (-0.5, -0.25, 0.25, 0.5)
"""The signed target KLs, in nats. The sign is the direction of the offset."""
MAX_DOUBLINGS = 10
"""The search doubles the offset from ``max_activation`` at most this many times."""
BISECTIONS = 16
"""The search halves the bracket at most this many times after it passes the target."""
TOLERANCE = 0.05
"""The search stops when every KL is within this fraction of its target."""


def offset_interventions(
    runner: NeuronHookRunner, unit: Unit, offset: torch.Tensor
) -> dict[str, Mapping[int, Any]] | None:
    """Return ``hooks`` keyword arguments that add ``offset[row]`` to the unit, row by row.

    For a neuron pole, a positive offset moves the activation toward the pole. For a
    latent, the offset times the decoder direction is added to the output site. ``None``
    for a head.

    Args:
        runner: The model, which holds a latent's dictionary.
        unit: The unit to steer.
        offset: One signed offset per batch row, in activation units.

    Returns:
        The ``interventions`` or ``dictionary_interventions`` argument of
        ``runner.hooks``, or ``None`` for a head.

    Example:
        >>> import torch
        >>> from openinterpretability.core.identifiers import NeuronIdentifier
        >>> pole = NeuronIdentifier(model_name="m", layer=2, neuron_idx=1, pole="negative")
        >>> iv = offset_interventions(None, NeuronUnit(pole), torch.tensor([0.0, 2.0]))
        >>> iv["interventions"][2](torch.ones(2, 1, 3))[:, 0].tolist()
        [[1.0, 1.0, 1.0], [1.0, -1.0, 1.0]]
    """
    if isinstance(unit, NeuronUnit):
        # The negative pole is more active when the activation is lower, so its sign flips.
        idx = unit.ident.neuron_idx
        signed = offset if unit.ident.pole == "positive" else -offset

        def steer(act: torch.Tensor) -> torch.Tensor:
            """Add each row's signed offset to the target neuron activation.

            Args:
                act: MLP intermediate activations ``[batch, seq, d_mlp]``.
            """
            act = act.clone()
            act[..., idx] = act[..., idx] + signed.to(act)[:, None]
            return act

        return {"interventions": {unit.ident.layer: steer}}
    if isinstance(unit, FeatureUnit):
        # The latent moves by its activation times this row, so an offset adds this row.
        dictionary = unit.dictionary(runner)
        direction = dictionary.steps[unit.ident.feature_idx]

        def steer_latent(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            """Add each row's scaled decoder direction to the MLP output.

            Args:
                x: Dictionary input activation at the site.
                out: MLP output tensor written to the residual stream.
            """
            added = offset.to(direction)[:, None, None] * direction
            return out + dictionary.write(x, added).to(out)

        site = unit.profile.input_site
        return {"dictionary_interventions": {unit.ident.layer: (site, steer_latent)}}
    return None


@torch.no_grad()
def _next_log_probs(
    runner: NeuronHookRunner, ids: list[int], offset: torch.Tensor, unit: Unit
) -> torch.Tensor:
    """Return the next-token log-probabilities ``[len(offset), vocab]`` after ``ids``.

    Every row is the same prompt, so the batch needs no padding.

    Args:
        runner: The model.
        ids: The prompt's token ids.
        offset: One signed offset per row.
        unit: The unit to steer.
    """
    interventions = offset_interventions(runner, unit, offset)
    if interventions is None:
        raise ValueError(f"{type(unit).__name__} has no direction to steer along")
    batch = torch.tensor([ids] * len(offset), device=runner.device)
    with runner.hooks(**interventions):
        logits = runner.forward({"input_ids": batch, "attention_mask": torch.ones_like(batch)})
    return logits[:, -1].float().log_softmax(-1)


def calibrate_offsets(
    runner: NeuronHookRunner,
    unit: Unit,
    scale: float,
    encoded: Sequence[list[int]],
    target_kls: Sequence[float],
) -> tuple[list[float], list[float]]:
    """Return the offset size for each target, and the mean KL that it gives.

    The search starts at ``scale``. It doubles an offset until its KL passes the target,
    then bisects. It keeps the offset whose KL is nearest the target, relative to the
    target. When the KL stays below the target at the cap, it keeps the cap.

    Args:
        runner: The model.
        unit: The unit to steer.
        scale: The first offset, the unit's top activation.
        encoded: Each prompt's token ids.
        target_kls: The signed target KLs. The sign is the direction of the offset.

    Returns:
        Each target's offset size, and the mean KL at that offset, in the order of
        ``target_kls``.
    """
    signs = torch.tensor([math.copysign(1.0, t) for t in target_kls])
    sizes = torch.tensor([abs(t) for t in target_kls])
    zero = torch.zeros(1)
    base = [(ids, _next_log_probs(runner, ids, zero, unit)) for ids in encoded]

    def mean_kl(magnitude: torch.Tensor) -> torch.Tensor:
        """Return each target's KL, averaged over the prompts.

        Args:
            magnitude: One offset size per target.
        """
        total = torch.zeros(len(sizes))
        for ids, b in base:
            steered = _next_log_probs(runner, ids, signs * magnitude, unit)
            total += (b.exp() * (b - steered)).sum(-1).clamp(min=0).cpu()
        return total / len(encoded)

    # hi is inf until the KL passes the target. Until then the offset doubles.
    cap = scale * 2.0**MAX_DOUBLINGS
    lo, hi = torch.zeros(len(sizes)), torch.full((len(sizes),), math.inf)
    m = torch.full((len(sizes),), float(scale))
    best_m, best_kl = m.clone(), torch.zeros(len(sizes))
    best_err = torch.full((len(sizes),), math.inf)
    for _ in range(MAX_DOUBLINGS + BISECTIONS + 1):
        kl = mean_kl(m)
        err = (kl / sizes - 1).abs()
        better = err <= best_err
        best_m, best_kl = torch.where(better, m, best_m), torch.where(better, kl, best_kl)
        best_err = torch.minimum(err, best_err)
        below = kl < sizes
        # Stop when every target is met, or its KL is still below the target at the cap.
        if ((best_err <= TOLERANCE) | (below & (m >= cap))).all():
            break
        lo, hi = torch.where(below, m, lo), torch.where(below, hi, m)
        m = torch.where(torch.isinf(hi), (m * 2).clamp(max=cap), (lo + hi) / 2)
    return best_m.tolist(), best_kl.tolist()


def kl_steered_texts(
    runner: NeuronHookRunner,
    unit: Unit,
    scale: float,
    *,
    prompts: Sequence[str] = OUTPUT_PROMPTS,
    target_kls: Sequence[float] = TARGET_KLS,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> KLSteeredTexts:
    """Continue every prompt at baseline and at the offset found for each target KL.

    Args:
        runner: The model.
        unit: A neuron pole or a dictionary latent.
        scale: Where the search starts, the unit's top activation (``max_activation``).
        prompts: The prompts to steer and continue.
        target_kls: The signed target KLs.
        max_new_tokens: The longest continuation.

    Returns:
        The baseline texts and one set of texts per target, each with its offset and KL.

    Raises:
        ValueError: The runner has no tokenizer, or the unit is a head.
    """
    if runner.tokenizer is None:
        raise ValueError("steered texts need a tokenizer")
    if offset_interventions(runner, unit, torch.zeros(1)) is None:
        raise ValueError(f"{type(unit).__name__} has no direction to steer along")
    encoded = [runner.tokenizer.encode(p, add_special_tokens=True) for p in prompts]
    offsets, kls = calibrate_offsets(runner, unit, scale, encoded, target_kls)
    # Rows: each prompt at baseline, then each prompt at each target's signed offset.
    signed = [0.0] * len(prompts)
    for i, t in enumerate(target_kls):
        signed += [math.copysign(offsets[i], t)] * len(prompts)
    interventions = offset_interventions(runner, unit, torch.tensor(signed))
    rows = [list(ids) for ids in encoded] * (1 + len(target_kls))
    texts = _continue(runner, rows, interventions, max_new_tokens)
    n = len(prompts)
    sets = [
        KLSteeredSet(
            target_kl=t, offset=offsets[i], kl=kls[i], texts=texts[(i + 1) * n : (i + 2) * n]
        )
        for i, t in enumerate(target_kls)
    ]
    return KLSteeredTexts(
        prompts=list(prompts), max_new_tokens=max_new_tokens, baseline=texts[:n], sets=sets
    )
