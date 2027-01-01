"""Causal metrics of a unit: sufficiency and necessity, ranked against comparable units.

Recorded in every verdict, never gated (docs/PROTOCOL.md §4). A neuron pole is ranked
against the same layer's neurons. An attention head is ranked against the same layer's
heads. A dictionary feature is ranked against the same dictionary's other latents.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from openinterpretability.core.schemas import (
    CausalMetrics,
    CausalPairEffect,
    CausalTarget,
    NeuronAuditSubmission,
    PatchEffect,
)
from openinterpretability.harness.hooks import NeuronHookRunner, pole_strength
from openinterpretability.harness.patching.patcher import (
    ActivationPatcher,
    Positions,
    logit_direction_metric,
    metric_change,
    next_token_kl,
)
from openinterpretability.harness.runtime.layer_major import map_layer_major, prompt_tokens


def claimed_token_weights(
    submission: NeuronAuditSubmission, runner: NeuronHookRunner
) -> tuple[torch.Tensor, list[str]] | None:
    """Equal vocabulary weights on a lookahead claim's single-token targets, if any resolve.

    Args:
        submission: Audit submission whose lookahead targets are resolved.
        runner: Hook runner providing the tokenizer and output vocabulary size.

    Returns:
        ``(weights, tokens)`` with uniform weights over resolved single-token targets,
        or ``None`` when the claim is not lookahead or no target resolves.

    Examples:
        >>> from types import SimpleNamespace
        >>> sub = SimpleNamespace(
        ...     lookahead=SimpleNamespace(is_lookahead=True, target_upcoming_tokens=["a", "b"])
        ... )
        >>> tok = SimpleNamespace(encode=lambda t, add_special_tokens=False: [1 if t == "a" else 3])
        >>> emb = SimpleNamespace(weight=torch.zeros(4, 2))
        >>> model = SimpleNamespace(get_output_embeddings=lambda: emb)
        >>> runner = SimpleNamespace(tokenizer=tok, model=model)
        >>> weights, tokens = claimed_token_weights(sub, runner)
        >>> (weights.tolist(), tokens)
        ([0.0, 0.5, 0.0, 0.5], ['a', 'b'])
    """
    tokenizer = runner.tokenizer
    if not submission.lookahead.is_lookahead or tokenizer is None:
        return None
    vocab = runner.model.get_output_embeddings().weight.shape[0]
    ids: dict[int, str] = {}
    for token in submission.lookahead.target_upcoming_tokens:
        encoded = tokenizer.encode(token, add_special_tokens=False)
        if len(encoded) == 1 and encoded[0] < vocab:
            ids.setdefault(encoded[0], token)
    if not ids:
        return None
    weights = torch.zeros(vocab)
    weights[list(ids)] = 1.0 / len(ids)
    return weights, list(ids.values())


def _neuron_changes(runner, ident, base: str, cf: str) -> tuple[Positions, int, torch.Tensor]:
    """Where to patch and score, and every neuron's strength change up to there.

    Args:
        runner: Hook runner used to read layer activations.
        ident: Neuron pole identifier specifying layer, index, and pole.
        base: Clean prompt text.
        cf: Counterfactual prompt text.
    """
    b, c = (  # the pass stops at the layer: no later layer or logits is needed
        pole_strength(runner.layer_activations(text, [ident.layer])[ident.layer][0], ident.pole)
        for text in (base, cf)
    )  # [seq, d_mlp]
    if b.shape != c.shape:
        return "last", -1, (b[-1] - c[-1]).abs()
    position = int((b[:, ident.neuron_idx] - c[:, ident.neuron_idx]).abs().argmax())
    return "all", position, (b[: position + 1] - c[: position + 1]).abs().amax(0)


def _head_changes(runner, ident, base: str, cf: str) -> tuple[Positions, int, torch.Tensor]:
    """The same for heads, with each head's change in write ``|W_O,h (z_base − z_cf)|``.

    The write change needs no head's mean output, so every head in the layer compares.

    Args:
        runner: Hook runner used to read head outputs.
        ident: Attention head identifier specifying layer and head index.
        base: Clean prompt text.
        cf: Counterfactual prompt text.
    """
    from openinterpretability.harness.heads import head_write_norms

    z_b, z_c = (runner.head_outputs(text, ident.layer)[0].float() for text in (base, cf))
    if z_b.shape != z_c.shape:
        return "last", -1, head_write_norms(runner, ident.layer, z_b[-1] - z_c[-1])
    changes = head_write_norms(runner, ident.layer, z_b - z_c)  # [seq, n_heads]
    position = int(changes[:, ident.head_idx].argmax())
    return "all", position, changes[: position + 1].amax(0)


def causal_metrics(
    submission: NeuronAuditSubmission,
    runner: NeuronHookRunner,
    *,
    freeze_downstream: bool = True,
    direct_effect: bool = False,
    null_neurons: int = 32,
    min_change: float = 0.0,
) -> CausalMetrics | None:
    """Sufficiency and necessity of the unit, each ranked against comparable units.

    Every minimal pair is patched clean → corrupted (sufficiency) and corrupted → clean
    (necessity). The patch is at the position where the unit differs most between the two
    prompts. When their lengths differ, it is the final position, since only that can be
    patched. A neuron pole's difference is its strength change. A head's or a dictionary
    latent's difference is the change in its write to the residual stream. The effect is
    scored there on a target that favours no unit:

    * ``claimed_tokens``: a lookahead claim's upcoming tokens, as their mean logit minus
      the vocabulary mean (signed);
    * ``next_token_kl``: otherwise, KL(unpatched ‖ patched) of the next-token distribution.

    The same patch is applied, one unit at a time, to ``null_neurons`` comparable units.
    They are the units of the same kind and layer whose change between the two prompts is
    most similar. That is neurons, the other heads, or the dictionary's other latents. A score is
    the median over pairs of the unit's |effect| percentile among theirs. So 0.5 means
    "no more influential than a unit that changes as much".

    Pairs where the unit moves by at most ``min_change`` (controls) carry no causal
    signal and are skipped; with none left the result is ``None``.

    Two alternatives read wrongly on real models. Dividing by the whole clean/corrupted
    gap (protocol < 0.5) reads ≈ 0 for any single neuron, because the gap sums every
    component's contribution. Ranking against *random* neurons reads ≈ 1, because minimal
    pairs are built to change this neuron and most others barely change at all.

    Args:
        submission: Audit submission containing the unit and counterfactual pairs.
        runner: Hook runner wrapping the model under test.
        freeze_downstream: Whether to freeze the outputs of later MLP layers. This blocks
            their erasure response. Later attention layers can still compensate.
        direct_effect: Whether to also freeze later attention outputs and the final
            norm's scale, so that the scores rank direct effects only.
        null_neurons: Number of matched comparison units per pair.
        min_change: Minimum unit change required for a pair to be scored.

    Returns:
        Aggregated :class:`CausalMetrics` over all scored pairs, or ``None`` when no pair
        exceeds ``min_change``.
    """
    claimed = claimed_token_weights(submission, runner)
    target: CausalTarget = "claimed_tokens" if claimed else "next_token_kl"
    setup = _PairSetup(
        submission.identifier, *_unit_patching(submission, runner), claimed,
        min_change, null_neurons, freeze_downstream, direct_effect,
    )  # fmt: skip
    items = list(enumerate(submission.counterfactuals))
    texts = [t for _, p in items for t in (p.base_prompt, p.counterfactual_prompt)]
    results = map_layer_major(
        runner,
        setup.patched,
        items,
        tokens=prompt_tokens(runner, texts),  # pragma: no mutate, equivalent: sets the worker count
    )  # the pairs run at once when the model streams (harness/layer_major.py)
    scores: dict[str, list[float]] = {"sufficiency": [], "necessity": []}
    effects: dict[str, list[float]] = {"sufficiency": [], "necessity": []}
    nulls: list[int] = []
    pairs: list[CausalPairEffect] = []
    for index, own, n_null in filter(None, results):
        nulls.append(n_null)
        patched: dict[str, PatchEffect] = {}
        for kind, (unit_effect, *others) in own.items():
            patched[kind], percentile = _patch_effect(unit_effect, others)
            effects[kind].append(unit_effect)
            scores[kind].append(percentile)
        pairs.append(CausalPairEffect(pair_index=index, **patched))

    if not effects["sufficiency"]:
        return None
    tokens = claimed[1] if claimed else []
    held = {"hydra_mitigated": freeze_downstream or direct_effect, "direct_effect": direct_effect}
    return _metrics(scores, effects, nulls, pairs, target, tokens, held)


@dataclass(frozen=True)
class _PairSetup:
    """What patching one counterfactual pair needs (:func:`causal_metrics`)."""

    ident: Any
    changes: Any
    patch: Any
    claimed: Any
    min_change: float
    null_neurons: int
    freeze_downstream: bool
    direct_effect: bool

    def patched(self, item: tuple[int, Any]) -> tuple[int, dict, int] | None:
        """One pair's unit and null effects per direction, or None if it isn't scored.

        Args:
            item: ``(pair_index, pair)`` tuple from the submission's counterfactual list.
        """
        index, pair = item
        positions, position, change = self.changes(pair.base_prompt, pair.counterfactual_prompt)
        if float(change[self.ident.index]) <= self.min_change:
            return None
        null = _matched_units(change, self.ident.index, self.null_neurons)
        effect = (
            metric_change(logit_direction_metric(self.claimed[0], position))
            if self.claimed
            else next_token_kl(position)
        )
        runs = {
            "sufficiency": (pair.base_prompt, pair.counterfactual_prompt),
            "necessity": (pair.counterfactual_prompt, pair.base_prompt),
        }
        options = {
            "effect": effect, "positions": positions,
            "freeze_downstream": self.freeze_downstream, "direct_effect": self.direct_effect,
        }  # fmt: skip
        units = [self.ident.index, *null]
        own = {kind: self.patch(src, dst, units, **options) for kind, (src, dst) in runs.items()}
        return index, own, len(null)


def _metrics(scores, effects, nulls, pairs, target, tokens, held) -> CausalMetrics:
    """The medians over the scored pairs.

    Args:
        scores: Per-direction lists of unit ``|effect|`` percentiles across scored pairs.
        effects: Per-direction lists of raw unit patch effects across scored pairs.
        nulls: Number of matched null units used for each scored pair.
        pairs: Per-pair causal effect records.
        target: Metric target kind (``"claimed_tokens"`` or ``"next_token_kl"``).
        tokens: Resolved target upcoming token strings, or an empty list.
        held: ``hydra_mitigated`` and ``direct_effect``: what the patches held fixed.
    """
    return CausalMetrics(
        sufficiency_score=_robust_unit(scores["sufficiency"]),
        necessity_score=_robust_unit(scores["necessity"]),
        **held,
        target=target,
        target_tokens=tokens,
        sufficiency_effect=round(statistics.median(effects["sufficiency"]), 9),
        necessity_effect=round(statistics.median(effects["necessity"]), 9),
        null_neurons=min(nulls),
        pairs_scored=len(effects["sufficiency"]),
        pairs=pairs,
    )


def _patch_effect(own: float, others: list[float]) -> tuple[PatchEffect, float]:
    """The unit's patch effect against its matched units', and its |effect| percentile.

    Args:
        own: Patch effect of the target unit.
        others: Patch effects of the matched comparison units.
    """
    null_effects = sorted(abs(o) for o in others)
    percentile = _percentile(abs(own), null_effects)
    effect = PatchEffect(
        effect=round(own, 9),
        percentile=round(percentile, 6) if math.isfinite(percentile) else None,
        null_median=round(statistics.median(null_effects), 9) if null_effects else 0.0,
        null_max=round(null_effects[-1], 9) if null_effects else 0.0,
    )
    return effect, percentile


def _unit_patching(submission: NeuronAuditSubmission, runner: NeuronHookRunner):
    """Return ``changes(base, cf)`` and ``patch(source, target, units, **options)``.

    They are the functions for the kind of unit that ``submission`` is about.

    Args:
        submission: Audit submission identifying the unit kind and site.
        runner: Hook runner wrapping the model under test.
    """
    from openinterpretability.harness.features import patch_features, write_changes
    from openinterpretability.harness.heads import patch_heads
    from openinterpretability.harness.units import FeatureUnit, submission_unit

    # Dispatch by unit kind so features, attention heads, and neurons share one interface.
    ident, unit = submission.identifier, submission_unit(submission)
    if isinstance(unit, FeatureUnit):
        dictionary, site = unit.dictionary(runner), unit.profile.input_site
        return (
            lambda base, cf: write_changes(runner, dictionary, ident, site, base, cf),
            lambda source, target, units, **options: patch_features(
                runner, dictionary, site, source, target, ident.layer, units, **options
            ),
        )
    if ident.kind == "attn_head":
        return (
            lambda base, cf: _head_changes(runner, ident, base, cf),
            lambda source, target, units, **options: patch_heads(
                runner, source, target, ident.layer, units, **options
            ),
        )
    patcher = ActivationPatcher(runner)
    return (
        lambda base, cf: _neuron_changes(runner, ident, base, cf),
        lambda source, target, units, **options: patcher.patch_many(
            source, target, ident.layer, units, ident.pole, **options
        ),
    )


def _matched_units(change: torch.Tensor, index: int, k: int) -> list[int]:
    """The ``k`` other units whose ``change`` is closest to unit ``index``'s.

    Args:
        change: Per-unit activation or write change magnitude across the layer.
        index: Index of the target unit to exclude from the null set.
        k: Maximum number of comparison units to select.
    """
    order = (change - change[index]).abs().argsort(stable=True).tolist()
    return [n for n in order if n != index][:k]


def _percentile(value: float, null: Sequence[float]) -> float:
    """Fraction of ``null`` below ``value``, counting ties as half.

    Args:
        value: Target unit's absolute effect magnitude.
        null: Comparison units' absolute effect magnitudes.
    """
    if not null:
        return math.nan
    below = sum(n < value for n in null)
    ties = sum(n == value for n in null)
    return (below + 0.5 * ties) / len(null)


def _robust_unit(values: Sequence[float]) -> float:
    """Return the median of finite ``values`` clamped to ``[0, 1]``, or 0.0 if empty.

    Args:
        values: Percentile values across scored pairs, possibly containing NaN.
    """
    finite = [v for v in values if math.isfinite(v)]
    return round(min(1.0, max(0.0, statistics.median(finite))), 6) if finite else 0.0
