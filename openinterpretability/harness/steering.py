"""Steering samples: continue neutral prompts with a unit clamped high or ablated.

Every prompt is continued under each intervention, applied at every position of the
prompt and of the continuation:

* baseline: no intervention;
* ablated: the unit's own ablation (a neuron's pole zeroed, or a dictionary latent's
  write removed), as in the causal and lookahead measurements;
* clamped: a neuron's activation is set to the pole's signed top activation
  (``max_activation``) times each multiple. A latent's activation is set to that value.

All prompts and interventions decode as one left-padded batch, greedily, so a sample
is deterministic given the weights. The prompts are fixed and unrelated to any
hypothesis. So a coherent drift at 1–2× says what the unit makes the model write. Drift
only at 4× is off-distribution and weak evidence. A head writes a subspace with no
"high" setting, so heads get no samples.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from openinterpretability.core.steering import SteeringSample, SteeringSamples
from openinterpretability.harness.hooks import NeuronHookRunner, isolate_pole
from openinterpretability.harness.units import FeatureUnit, NeuronUnit, Unit

PROMPTS = (
    "The weather today is",
    "I went to the shop and bought",
    "The best way to learn is",
    "Once upon a time,",
    "The report concluded that",
)
MULTIPLES = (1.0, 2.0, 4.0)
MAX_NEW_TOKENS = 24


def _neuron_steer_hook(
    unit: NeuronUnit, ablate: torch.Tensor, clamp: torch.Tensor, clamped: torch.Tensor
):
    """Build an MLP activation hook that ablates or clamps one neuron pole per batch row.

    Args:
        unit: Target neuron pole unit to steer.
        ablate: Boolean mask ``[batch]`` selecting rows whose pole is ablated.
        clamp: Non-negative clamp strengths ``[batch]`` (NaN where not clamped).
        clamped: Boolean mask ``[batch]`` marking rows with finite clamp values.
    """
    idx, pole = unit.ident.neuron_idx, unit.ident.pole
    signed = clamp if pole == "positive" else -clamp

    def steer(act: torch.Tensor) -> torch.Tensor:
        """Apply row-wise pole ablation and clamping to MLP activations ``act``.

        Args:
            act: Layer MLP activation tensor of shape ``[batch, seq, width]``.
        """
        act = act.clone()
        a = act[..., idx]
        a = torch.where(ablate.to(a.device)[:, None], a - isolate_pole(a, pole), a)
        value = signed.to(a)[:, None]
        act[..., idx] = torch.where(clamped.to(a.device)[:, None], value, a)
        return act

    return steer


def _latent_steer_hook(
    runner: NeuronHookRunner,
    unit: FeatureUnit,
    ablate: torch.Tensor,
    clamp: torch.Tensor,
    clamped: torch.Tensor,
):
    """Build a dictionary intervention hook that ablates or clamps one latent per row.

    Args:
        runner: Model runner providing the feature's sparse dictionary.
        unit: Target sparse-dictionary feature unit to steer.
        ablate: Boolean mask ``[batch]`` selecting rows whose latent write is zeroed.
        clamp: Non-negative clamp strengths ``[batch]`` (NaN where not clamped).
        clamped: Boolean mask ``[batch]`` marking rows with finite clamp values.
    """
    dictionary, f = unit.dictionary(runner), unit.ident.feature_idx
    direction = dictionary.w_dec[f]

    def steer_latent(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Adjust ``out`` by the decoder delta that ablates or clamps feature ``f``.

        Args:
            x: Dictionary input activations at ``unit.profile.input_site``.
            out: Model output tensor reconstructed by the dictionary.
        """
        a = dictionary.feature(x, f)
        target = torch.where(ablate.to(a.device)[:, None], torch.zeros_like(a), a)
        value = clamp.to(a)[:, None]
        target = torch.where(clamped.to(a.device)[:, None], value, target)
        return out + ((target - a).unsqueeze(-1) * direction).to(out.dtype)

    return steer_latent


def steering_interventions(
    runner: NeuronHookRunner, unit: Unit, ablate: torch.Tensor, clamp: torch.Tensor
) -> dict[str, Mapping[int, Any]] | None:
    """Return ``hooks`` keyword arguments that ablate or clamp the unit, row by row.

    They ablate the unit in the batch rows where ``ablate`` is true. They clamp it to
    ``clamp`` (a strength) where that is not NaN. ``None`` for a head.

    Args:
        runner: Model runner used to load any feature dictionary.
        unit: Auditable unit to steer (neuron pole, feature latent, or head).
        ablate: Boolean mask ``[batch]`` marking rows to ablate.
        clamp: Float tensor ``[batch]`` of clamp strengths, with NaN where not clamped.
    """
    clamped = ~torch.isnan(clamp)
    if isinstance(unit, NeuronUnit):
        hook = _neuron_steer_hook(unit, ablate, clamp, clamped)
        return {"interventions": {unit.ident.layer: hook}}
    if isinstance(unit, FeatureUnit):
        hook = _latent_steer_hook(runner, unit, ablate, clamp, clamped)
        return {"dictionary_interventions": {unit.ident.layer: (unit.profile.input_site, hook)}}
    return None


@torch.no_grad()
def _continue(
    runner: NeuronHookRunner,
    rows: Sequence[list[int]],
    interventions: Mapping[str, Mapping[int, Any]],
    max_new_tokens: int,
) -> list[str]:
    """Return greedy continuations of every row of token ids, each cut at end-of-text.

    A model with ``generate`` decodes with its cache. One without (a test double) runs
    the whole sequence again at each step.

    Args:
        runner: Model runner executing greedy decoding under ``interventions``.
        rows: Token ID lists for every prompt-intervention row in the batch.
        interventions: Keyword arguments forwarded to :meth:`NeuronHookRunner.hooks`.
        max_new_tokens: Maximum number of continuation tokens generated per row.
    """
    tok = runner.tokenizer
    eos = getattr(tok, "eos_token_id", None)
    pad = getattr(tok, "pad_token_id", None)
    pad = (eos if pad is None else pad) or 0
    width = max(map(len, rows))
    # Left-pad so every prompt ends at column width - 1 for batched greedy decoding.
    ids = torch.tensor([[pad] * (width - len(r)) + r for r in rows], device=runner.device)
    mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows], device=ids.device)
    with runner.hooks(**interventions):
        if hasattr(runner.model, "generate"):
            seq = runner.model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad,
                eos_token_id=eos,
            )
        else:
            seq = ids
            for _ in range(max_new_tokens):
                nxt = runner.forward({"input_ids": seq, "attention_mask": mask})[:, -1].argmax(-1)
                seq = torch.cat([seq, nxt[:, None]], dim=1)
                mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
    texts = []
    for row in seq[:, width:].tolist():
        if eos in row:
            row = row[: row.index(eos)]
        texts.append(tok.decode(row))
    return texts


def steering_samples(
    runner: NeuronHookRunner,
    unit: Unit,
    max_activation: float,
    *,
    prompts: Sequence[str] = PROMPTS,
    multiples: Sequence[float] = MULTIPLES,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> SteeringSamples:
    """Continue every prompt at baseline, ablated, and clamped.

    The clamp is at each multiple of ``max_activation``.

    Args:
        runner: Model runner holding the model and tokenizer.
        unit: Auditable neuron or feature unit to steer.
        max_activation: Unit's peak activation scale multiplied by ``multiples``.
        prompts: Neutral prompt strings continued under every intervention.
        multiples: Scale factors applied to ``max_activation`` for clamped rows.
        max_new_tokens: Maximum number of continuation tokens generated per row.
    """
    if runner.tokenizer is None:
        raise ValueError("steering samples need a tokenizer")
    # Each prompt's rows: baseline, ablated, then clamped at each multiple.
    strengths = [math.nan, math.nan, *(max_activation * m for m in multiples)]
    per_prompt = len(strengths)
    clamp = torch.tensor(strengths * len(prompts))
    ablate = torch.tensor(([False, True] + [False] * len(multiples)) * len(prompts))
    interventions = steering_interventions(runner, unit, ablate, clamp)
    if interventions is None:
        raise ValueError(f"{type(unit).__name__} has no clamped-high setting to steer with")
    encoded = [runner.tokenizer.encode(p, add_special_tokens=True) for p in prompts]
    rows = [ids for ids in encoded for _ in range(per_prompt)]
    texts = _continue(runner, rows, interventions, max_new_tokens)
    samples = []
    for i, prompt in enumerate(prompts):
        baseline, ablated, *clamped = texts[i * per_prompt : (i + 1) * per_prompt]
        samples.append(
            SteeringSample(prompt=prompt, baseline=baseline, ablated=ablated, clamped=clamped)
        )
    return SteeringSamples(
        clamp_unit=max_activation,
        multiples=[float(m) for m in multiples],
        max_new_tokens=max_new_tokens,
        samples=samples,
    )
