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

A matched random control is clamped to the same value on the same prompts (#5069). For a
neuron pole it is a random other neuron in the same layer. For a latent it is a random
direction with the norm of the latent's decoder row. The next-token KL of the unit's
clamp and of the control's clamp is recorded at each multiple. So a reader can tell the
unit's drift from what any clamp of that size does.

With an output effect, a prompting baseline asks for the effect in a prefix. Every text
gets a fluency score (:mod:`~openinterpretability.harness.steering_fluency`, #5070).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from openinterpretability.core.steering import SteeringControl, SteeringSample, SteeringSamples
from openinterpretability.harness.hooks import NeuronHookRunner, isolate_pole
from openinterpretability.harness.steering_fluency import PROMPTING_TEMPLATE, steering_fluency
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
CONTROL_SEED = 0
"""The seed that chooses the matched random control (#5069)."""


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


def control_neuron(width: int, idx: int, seed: int) -> int:
    """Return a random neuron index below ``width`` that is not ``idx``.

    Args:
        width: The number of neurons in the layer.
        idx: The target neuron's index, which the control never is.
        seed: The seed of the choice. The same seed gives the same neuron.

    Returns:
        The control neuron's index in the layer.

    Raises:
        ValueError: The layer has fewer than two neurons.

    Example:
        >>> control_neuron(2, 0, seed=0), control_neuron(2, 1, seed=0)
        (1, 0)
    """
    if width < 2:
        raise ValueError(f"a layer of {width} neuron has no other neuron to control with")
    generator = torch.Generator().manual_seed(seed)
    j = int(torch.randint(width - 1, (1,), generator=generator))
    # Skip the target: indices at or above it move up by one.
    return j + (j >= idx)


def control_interventions(
    runner: NeuronHookRunner, unit: Unit, clamp: torch.Tensor, seed: int
) -> tuple[dict[str, Mapping[int, Any]], int | None]:
    """Return ``hooks`` keyword arguments that clamp the unit's matched random control.

    A neuron pole's control is :func:`control_neuron` in the same layer, with the same
    pole, so it is clamped to the same signed value. A latent's control is a random
    direction with the norm of the latent's decoder row. It has no activation to replace,
    so ``clamp`` times the direction is added at the latent's site. Rows where ``clamp``
    is NaN are not changed.

    Args:
        runner: Model runner, which gives the layer's width and the latent's dictionary.
        unit: The neuron pole or latent that the control matches.
        clamp: Float tensor ``[batch]`` of clamp strengths, with NaN where not clamped.
        seed: The seed of the control neuron or direction.

    Returns:
        The keyword arguments, and the control neuron's index (``None`` for a latent).

    Raises:
        ValueError: The unit is a head, which has no clamped-high setting.
    """
    if isinstance(unit, NeuronUnit):
        # The same pole on another neuron, so the unit's own clamp hook sets the same value.
        layer = unit.ident.layer
        j = control_neuron(runner.mlp_width(layer), unit.ident.neuron_idx, seed)
        control = NeuronUnit(unit.ident.model_copy(update={"neuron_idx": j}))
        ablate = torch.zeros(len(clamp), dtype=torch.bool)
        return steering_interventions(runner, control, ablate, clamp), j
    if isinstance(unit, FeatureUnit):
        decoder = unit.dictionary(runner).w_dec[unit.ident.feature_idx].float().cpu()
        generator = torch.Generator().manual_seed(seed)
        direction = torch.randn(decoder.shape, generator=generator)
        # Scale to the decoder row's norm, so one unit of clamp writes as much as the latent.
        direction = direction * (decoder.norm() / direction.norm())
        added = torch.nan_to_num(clamp.float())[:, None, None] * direction

        def steer_control(_x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            """Add each row's clamp strength times the control direction to ``out``.

            Args:
                _x: Dictionary input activations at the site, not read.
                out: The site's output tensor ``[batch, seq, d_model]``.
            """
            return out + added.to(out)

        site = unit.profile.input_site
        return {"dictionary_interventions": {unit.ident.layer: (site, steer_control)}}, None
    raise ValueError(f"{type(unit).__name__} has no clamped-high setting to steer with")


@torch.no_grad()
def next_token_kls(
    runner: NeuronHookRunner,
    encoded: Sequence[list[int]],
    strengths: Sequence[float],
    interventions: Any,
) -> list[float]:
    """Return the mean next-token KL(baseline ‖ clamped) at each clamp strength.

    The KL is of the next token after the last prompt token, averaged over the prompts.
    Each prompt runs as one batch: a baseline row, then one row per strength. So the
    batch needs no padding.

    Args:
        runner: Model runner holding the model.
        encoded: Each prompt's token ids.
        strengths: The clamp strengths, in activation units.
        interventions: Maps a ``[batch]`` clamp tensor, NaN in the baseline row, to the
            ``hooks`` keyword arguments that clamp at those strengths.

    Returns:
        One mean KL per strength, in nats, in the order of ``strengths``.
    """
    clamp = torch.tensor([math.nan, *strengths])
    hooks = interventions(clamp)
    total = torch.zeros(len(strengths))
    for ids in encoded:
        batch = torch.tensor([list(ids)] * len(clamp), device=runner.device)
        with runner.hooks(**hooks):
            logits = runner.forward({"input_ids": batch, "attention_mask": torch.ones_like(batch)})
        log_probs = logits[:, -1].float().log_softmax(-1)
        base = log_probs[0]
        total += (base.exp() * (base - log_probs[1:])).sum(-1).clamp(min=0).cpu()
    return (total / len(encoded)).tolist()


@torch.no_grad()
def _generate(
    runner: NeuronHookRunner,
    rows: Sequence[list[int]],
    interventions: Mapping[str, Mapping[int, Any]],
    max_new_tokens: int,
) -> list[list[int]]:
    """Return the greedy continuation of every row of token ids, each cut at end-of-text.

    A model with ``generate`` decodes with its cache. One without (a test double) runs
    the whole sequence again at each step.

    Args:
        runner: Model runner executing greedy decoding under ``interventions``.
        rows: Token ID lists for every prompt-intervention row in the batch.
        interventions: Keyword arguments forwarded to :meth:`NeuronHookRunner.hooks`.
        max_new_tokens: Maximum number of continuation tokens generated per row.

    Returns:
        The new token ids of each row, in the order of ``rows``, without the end-of-text
        token and what follows it.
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
    out = []
    for row in seq[:, width:].tolist():
        if eos in row:
            row = row[: row.index(eos)]
        out.append(row)
    return out


def _continue(
    runner: NeuronHookRunner,
    rows: Sequence[list[int]],
    interventions: Mapping[str, Mapping[int, Any]],
    max_new_tokens: int,
) -> list[str]:
    """Return the text of :func:`_generate`'s continuation of every row.

    Args:
        runner: Model runner executing greedy decoding under ``interventions``.
        rows: Token ID lists for every prompt-intervention row in the batch.
        interventions: Keyword arguments forwarded to :meth:`NeuronHookRunner.hooks`.
        max_new_tokens: Maximum number of continuation tokens generated per row.
    """
    generated = _generate(runner, rows, interventions, max_new_tokens)
    return [runner.tokenizer.decode(row) for row in generated]


def _matched_control(
    runner: NeuronHookRunner,
    unit: Unit,
    encoded: Sequence[list[int]],
    values: Sequence[float],
    max_new_tokens: int,
    seed: int,
) -> tuple[SteeringControl, list[list[int]]]:
    """Continue every prompt with the matched control clamped, and measure both KLs.

    Args:
        runner: Model runner holding the model and tokenizer.
        unit: The neuron pole or latent that the control matches.
        encoded: Each prompt's token ids.
        values: The clamp strengths, one per multiple.
        max_new_tokens: Maximum number of continuation tokens generated per row.
        seed: The seed of the control neuron or direction.

    Returns:
        The control with the unit's and the control's KLs, and the control's continuations
        as token ids: each prompt's continuation at each strength, prompt by prompt.
    """

    def unit_iv(clamp: torch.Tensor) -> dict[str, Mapping[int, Any]] | None:
        """Clamp the unit itself in each row where ``clamp`` is not NaN.

        Args:
            clamp: Float tensor ``[batch]`` of clamp strengths.
        """
        ablate = torch.zeros(len(clamp), dtype=torch.bool)
        return steering_interventions(runner, unit, ablate, clamp)

    def control_iv(clamp: torch.Tensor) -> dict[str, Mapping[int, Any]]:
        """Clamp the control in each row where ``clamp`` is not NaN.

        Args:
            clamp: Float tensor ``[batch]`` of clamp strengths.
        """
        return control_interventions(runner, unit, clamp, seed)[0]

    # The control's rows: each prompt clamped at each strength.
    hooks, neuron = control_interventions(runner, unit, torch.tensor(values * len(encoded)), seed)
    rows = [ids for ids in encoded for _ in values]
    generated = _generate(runner, rows, hooks, max_new_tokens)
    control = SteeringControl(
        seed=seed,
        control_neuron=neuron,
        unit_kl=next_token_kls(runner, encoded, values, unit_iv),
        control_kl=next_token_kls(runner, encoded, values, control_iv),
    )
    return control, generated


def _prompting_baseline(
    runner: NeuronHookRunner,
    prompts: Sequence[str],
    output_effect: str | None,
    max_new_tokens: int,
) -> tuple[str | None, list[list[int]]]:
    """Continue each prompt with no intervention, after a prefix that asks for the effect.

    Args:
        runner: Model runner holding the model and tokenizer.
        prompts: The neutral prompts.
        output_effect: The hypothesis's output effect. Blank or ``None`` means no baseline.
        max_new_tokens: Maximum number of continuation tokens generated per row.

    Returns:
        The template and each prompt's token ids, or ``None`` and ``[]`` with no effect.
    """
    effect = (output_effect or "").strip()
    if not effect:
        return None, []
    texts = [PROMPTING_TEMPLATE.format(effect=effect, prompt=p) for p in prompts]
    rows = [runner.tokenizer.encode(text, add_special_tokens=True) for text in texts]
    return PROMPTING_TEMPLATE, _generate(runner, rows, {}, max_new_tokens)


def _samples(
    tok: Any,
    prompts: Sequence[str],
    own: Sequence[list[int]],
    control: Sequence[list[int]],
    prompted: Sequence[list[int]],
) -> list[SteeringSample]:
    """Decode each prompt's continuations into one sample.

    Args:
        tok: The tokenizer that decodes the token ids.
        prompts: The neutral prompts.
        own: The unit's continuations, prompt by prompt: baseline, ablated, clamped.
        control: The control's continuations, prompt by prompt, one row per multiple.
        prompted: The prompting baseline's continuations, one per prompt, or none.
    """
    per_prompt, k = len(own) // len(prompts), len(control) // len(prompts)
    samples = []
    for i, prompt in enumerate(prompts):
        baseline, ablated, *clamped = map(tok.decode, own[i * per_prompt : (i + 1) * per_prompt])
        samples.append(
            SteeringSample(
                prompt=prompt,
                baseline=baseline,
                ablated=ablated,
                clamped=clamped,
                control=[tok.decode(r) for r in control[i * k : (i + 1) * k]],
                prompted=tok.decode(prompted[i]) if prompted else None,
            )
        )
    return samples


def steering_samples(
    runner: NeuronHookRunner,
    unit: Unit,
    max_activation: float,
    *,
    output_effect: str | None = None,
    prompts: Sequence[str] = PROMPTS,
    multiples: Sequence[float] = MULTIPLES,
    max_new_tokens: int = MAX_NEW_TOKENS,
    control_seed: int = CONTROL_SEED,
) -> SteeringSamples:
    """Continue every prompt at baseline, ablated, clamped, and with the control clamped.

    The clamp is at each multiple of ``max_activation``. The control is the matched random
    control of :func:`control_interventions`. The next-token KL of the unit's clamp and of
    the control's clamp is recorded at each multiple. With an ``output_effect``, each
    prompt is also continued after :data:`PROMPTING_TEMPLATE`, with no intervention. Each
    continuation gets a fluency score, given the neutral prompt alone
    (:func:`~openinterpretability.harness.steering_fluency.steering_fluency`).

    Args:
        runner: Model runner holding the model and tokenizer.
        unit: Auditable neuron or feature unit to steer.
        max_activation: Unit's peak activation scale multiplied by ``multiples``.
        output_effect: The hypothesis's output effect, for the prompting baseline.
            ``None``, empty or blank text means no prompting baseline.
        prompts: Neutral prompt strings continued under every intervention.
        multiples: Scale factors applied to ``max_activation`` for clamped rows.
        max_new_tokens: Maximum number of continuation tokens generated per row.
        control_seed: The seed of the control neuron or direction.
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
    tok = runner.tokenizer
    encoded = [tok.encode(p, add_special_tokens=True) for p in prompts]
    rows = [ids for ids in encoded for _ in range(per_prompt)]
    generated = _generate(runner, rows, interventions, max_new_tokens)
    values = [max_activation * m for m in multiples]
    control, control_ids = _matched_control(
        runner, unit, encoded, values, max_new_tokens, control_seed
    )
    template, prompted_ids = _prompting_baseline(runner, prompts, output_effect, max_new_tokens)
    return SteeringSamples(
        clamp_unit=max_activation,
        multiples=[float(m) for m in multiples],
        max_new_tokens=max_new_tokens,
        samples=_samples(tok, prompts, generated, control_ids, prompted_ids),
        control=control,
        prompting_template=template,
        fluency=steering_fluency(runner, encoded, generated, control_ids, prompted_ids),
    )
