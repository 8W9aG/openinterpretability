"""Activation patching on single neuron poles.

Two directions are supported:

* **Denoising** (clean -> corrupted): run the corrupted prompt but inject the
  neuron's activation cached from the clean run. The normalised recovery of the
  clean behaviour measures *sufficiency*.
* **Noising** (corrupted -> clean): run the clean prompt but inject the activation
  from the corrupted run (a resample ablation). The normalised movement towards
  the corrupted behaviour measures *necessity*.

Only the requested pole is swapped. The opposite pole keeps its own value. Two options
hold later components at their values from the unpatched run
(:mod:`openinterpretability.harness.patching.downstream`):

* ``freeze_downstream=True`` holds the outputs of every later MLP. This blocks the
  erasure response of the later MLPs. Late MLPs push down the most likely token, and an
  upstream ablation weakens that push (McGrath et al., 2023). The freeze does not block
  the Hydra effect of that paper, which is compensation by later attention layers. Later
  attention layers can still compensate, and so can the scale of the final norm (Rushing
  & Nanda, 2024). So the measured effect is not the neuron's direct effect.
* ``direct_effect=True`` also holds every later attention output and the final norm's
  scale. Then the measured effect is the direct effect.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import torch

from openinterpretability.core.exceptions import ShapeMismatchError
from openinterpretability.core.schemas import Pole
from openinterpretability.harness.hooks import Inputs, NeuronHookRunner
from openinterpretability.harness.patching.downstream import target_pass
from openinterpretability.harness.patching.patcher_helpers import (
    Positions,
    _batch_pole_injector,
    _pole_injector,
)
from openinterpretability.harness.runtime.memory import stream_rows

Metric = Callable[[torch.Tensor], torch.Tensor]
# (patched logits [1, seq, vocab], unpatched target logits [1, seq, vocab]) -> effect
Effect = Callable[[torch.Tensor, torch.Tensor], float]


class NeuronRef(Protocol):
    """Anything that names one neuron pole."""

    layer: int
    neuron_idx: int
    pole: Pole


def token_logit_metric(token_id: int, position: int = -1) -> Metric:
    """Logit of ``token_id`` at ``position`` (averaged over the batch).

    Args:
        token_id: Vocabulary index of the tracked token.
        position: Sequence position to score.

    Returns:
        The metric.

    Examples:
        >>> logits = torch.tensor([[[1.0, 4.0]]])
        >>> float(token_logit_metric(1)(logits))
        4.0
    """
    return lambda logits: logits[:, position, token_id].mean()


def logit_diff_metric(correct_id: int, incorrect_id: int, position: int = -1) -> Metric:
    """Logit of ``correct_id`` minus logit of ``incorrect_id`` at ``position`` (batch mean).

    Args:
        correct_id: Vocabulary index of the target token.
        incorrect_id: Vocabulary index of the foil token.
        position: Sequence position to score.

    Returns:
        The metric.

    Examples:
        >>> logits = torch.tensor([[[1.0, 4.0]]])
        >>> float(logit_diff_metric(1, 0)(logits))
        3.0
    """
    return lambda logits: (
        logits[:, position, correct_id] - logits[:, position, incorrect_id]
    ).mean()


def logit_direction_metric(weights: torch.Tensor, position: int = -1) -> Metric:
    """Projection of the logits at ``position`` onto a vocabulary direction (batch mean).

    ``weights`` is centred first, so the shared logit offset (which softmax ignores)
    cannot move the metric. With weights 1/k on k tokens this is the mean logit of
    those tokens minus the mean logit over the vocabulary.

    Args:
        weights: Vocabulary weight vector ``[vocab]`` defining the direction.
        position: Sequence position to score.

    Returns:
        The metric.

    Examples:
        >>> logits = torch.tensor([[[1.0, 4.0]]])
        >>> float(logit_direction_metric(torch.tensor([0.0, 1.0]))(logits))
        1.5
    """
    w = weights.float()
    w = w - w.mean()
    return lambda logits: (logits[:, position].float() @ w.to(logits.device)).mean()


def metric_change(metric: Metric) -> Effect:
    """Signed change in ``metric`` caused by the patch.

    Args:
        metric: Scalar logit metric applied to patched and unpatched logits.

    Returns:
        The effect.

    Examples:
        >>> logits = torch.tensor([[[1.0, 4.0]]])
        >>> metric_change(token_logit_metric(1))(logits + 2, logits)
        2.0
    """
    return lambda patched, target: float(metric(patched)) - float(metric(target))


def next_token_kl(position: int = -1) -> Effect:
    """KL(unpatched ‖ patched) between next-token distributions at ``position``.

    Args:
        position: Sequence position whose next-token distribution is compared.

    Returns:
        The effect, in nats.

    Examples:
        >>> logits = torch.tensor([[[1.0, 4.0]]])
        >>> next_token_kl()(logits, logits)
        0.0
        >>> next_token_kl()(-logits, logits) > 1
        True
    """

    def effect(patched: torch.Tensor, target: torch.Tensor) -> float:
        """Compute KL divergence from ``target`` logits to ``patched`` logits.

        Args:
            patched: Logits from the patched run ``[batch, seq, vocab]``.
            target: Logits from the unpatched target run ``[batch, seq, vocab]``.
        """
        p = torch.log_softmax(target[:, position].float(), dim=-1)
        q = torch.log_softmax(patched[:, position].float(), dim=-1)
        return max(0.0, float((p.exp() * (p - q)).sum(-1).mean()))

    return effect


def _normalised(patched: float, baseline: float, reference: float, eps: float = 1e-6) -> float:
    """Return the fraction of the ``reference - baseline`` gap closed by ``patched``.

    Args:
        patched: Metric value after patching.
        baseline: Metric value on the unpatched target run.
        reference: Metric value on the source run.
        eps: Minimum gap magnitude below which recovery is undefined (NaN).
    """
    denom = reference - baseline
    return math.nan if abs(denom) < eps else (patched - baseline) / denom


@dataclass(frozen=True)
class PatchResult:
    """Outcome of patching a neuron pole from a source run into a target run.

    ``baseline`` is the target run's metric, ``reference`` the source run's, and
    ``patched`` the target run with the source activation injected.
    """

    baseline_metric: float
    reference_metric: float
    patched_metric: float
    logit_delta: torch.Tensor  # patched - baseline logits at the final position, [vocab]

    @property
    def metric_delta(self) -> float:
        """The patched metric minus the baseline metric.

        Examples:
            >>> result = PatchResult(1.0, 3.0, 2.0, logit_delta=torch.zeros(1))
            >>> result.metric_delta
            1.0
        """
        return self.patched_metric - self.baseline_metric

    @property
    def recovery(self) -> float:
        """Fraction of the source-vs-target metric gap closed by the patch (NaN if no gap).

        Examples:
            >>> result = PatchResult(1.0, 3.0, 2.0, logit_delta=torch.zeros(1))
            >>> result.recovery
            0.5
        """
        return _normalised(self.patched_metric, self.baseline_metric, self.reference_metric)


@dataclass(frozen=True)
class AblationResult:
    """The patch results of one ablation over several source prompts."""

    per_source: list[PatchResult] = field(default_factory=list)

    @property
    def mean_metric_delta(self) -> float:
        """The mean metric delta over the source prompts.

        Examples:
            >>> result = PatchResult(1.0, 3.0, 2.0, logit_delta=torch.zeros(1))
            >>> AblationResult([result, result]).mean_metric_delta
            1.0
        """
        return sum(r.metric_delta for r in self.per_source) / len(self.per_source)

    @property
    def mean_recovery(self) -> float:
        """The mean recovery over the prompts where it is defined; NaN when none is.

        Examples:
            >>> result = PatchResult(1.0, 3.0, 2.0, logit_delta=torch.zeros(1))
            >>> AblationResult([result]).mean_recovery, AblationResult([]).mean_recovery
            (0.5, nan)
        """
        finite = [r.recovery for r in self.per_source if math.isfinite(r.recovery)]
        return sum(finite) / len(finite) if finite else math.nan


class ActivationPatcher:
    """Patch one neuron pole's activation between two runs (see the module docstring).

    Args:
        runner: Hook runner holding the model to patch.
    """

    def __init__(self, runner: NeuronHookRunner) -> None:
        self.runner = runner

    def patch(
        self,
        source: Inputs,
        target: Inputs,
        neuron: NeuronRef,
        *,
        metric: Metric | None = None,
        positions: Positions = "all",
        freeze_downstream: bool = False,
        direct_effect: bool = False,
    ) -> PatchResult:
        """Inject ``neuron``'s pole activation from the ``source`` run into the ``target`` run.

        If ``metric`` is omitted it defaults to the logit of the source run's
        top-1 next token at the final position.

        Args:
            source: Source prompt or encoded inputs supplying the cached pole activation.
            target: Target prompt or encoded inputs receiving the patch.
            neuron: Layer, index, and pole of the neuron to patch.
            metric: Optional logit metric; defaults to the source top-1 token logit.
            positions: Patch ``"all"`` token positions or only the ``"last"`` position.
            freeze_downstream: Pin later MLP outputs to target values to block self-repair.
            direct_effect: Also pin later attention outputs and the final norm's scale.

        Returns:
            The metrics of the two runs and of the patched run.

        Raises:
            ShapeMismatchError: ``positions`` is ``"all"`` and the runs differ in length.
        """
        runner = self.runner
        layer, idx, pole = neuron.layer, neuron.neuron_idx, neuron.pole
        source_logits, source_cache = runner.run_with_cache(source, [layer])
        target_enc = runner.encode(target)
        target_logits, target_cache, held = target_pass(
            runner, target_enc, layer, [layer],
            freeze_downstream=freeze_downstream, direct_effect=direct_effect,
        )  # fmt: skip

        src_act, tgt_act = source_cache[layer], target_cache[layer]
        if positions == "all" and src_act.shape[:2] != tgt_act.shape[:2]:
            raise ShapeMismatchError(
                f"source {tuple(src_act.shape[:2])} and target {tuple(tgt_act.shape[:2])} "
                "differ in batch/sequence length; use positions='last' or align the prompts."
            )

        inject = _pole_injector(idx, src_act, pole, positions)
        patched_logits = held.run(runner, target_enc, {layer: inject})

        if metric is None:
            metric = token_logit_metric(int(source_logits[0, -1].argmax()))
        return PatchResult(
            baseline_metric=float(metric(target_logits)),
            reference_metric=float(metric(source_logits)),
            patched_metric=float(metric(patched_logits)),
            logit_delta=(patched_logits[0, -1] - target_logits[0, -1]).detach().cpu(),
        )

    def patch_many(
        self,
        source: Inputs,
        target: Inputs,
        layer: int,
        neuron_indices: Sequence[int],
        pole: Pole,
        *,
        effect: Effect,
        positions: Positions = "all",
        freeze_downstream: bool = False,
        direct_effect: bool = False,
        batch_size: int = 8,
    ) -> list[float]:
        """``effect`` of patching each neuron in ``layer``, one at a time, from source to target.

        With ``effect=metric_change(metric)`` this is :meth:`patch`'s ``metric_delta``.

        Each neuron gets its own row of a batch, so ``k`` neurons cost ``k / batch_size``
        forward passes instead of ``k``. A streamed model runs more rows per pass
        (:func:`~openinterpretability.harness.runtime.memory.stream_rows`). ``source`` and
        ``target`` must
        be single prompts.

        Args:
            source: Single source prompt supplying cached pole activations.
            target: Single target prompt receiving each neuron patch.
            layer: Decoder layer index containing ``neuron_indices``.
            neuron_indices: Neuron indices to patch independently.
            pole: Neuron pole sign to overwrite.
            effect: Callable mapping ``(patched_logits, target_logits)`` to a scalar score.
            positions: Patch ``"all"`` token positions or only the ``"last"`` position.
            freeze_downstream: Pin later MLP outputs to target values to block self-repair.
            direct_effect: Also pin later attention outputs and the final norm's scale.
            batch_size: Minimum number of neurons evaluated per forward pass.

        Returns:
            One effect for each neuron, in the order of ``neuron_indices``.

        Raises:
            ValueError: ``source`` or ``target`` holds more than one prompt.
            ShapeMismatchError: ``positions`` is ``"all"`` and the runs differ in length.
        """
        runner = self.runner
        src_act = runner.layer_activations(source, [layer])[layer]  # stops at the layer
        target_enc = runner.encode(target)
        target_logits, target_cache, held = target_pass(
            runner, target_enc, layer, [layer],
            freeze_downstream=freeze_downstream, direct_effect=direct_effect,
        )  # fmt: skip
        batch_size = stream_rows(runner, target_enc["input_ids"].shape[1], batch_size, logits=True)
        if src_act.shape[0] != 1 or target_cache[layer].shape[0] != 1:
            raise ValueError("patch_many takes one source and one target prompt")
        if positions == "all" and src_act.shape[:2] != target_cache[layer].shape[:2]:
            raise ShapeMismatchError(
                f"source {tuple(src_act.shape[:2])} and target "
                f"{tuple(target_cache[layer].shape[:2])} differ in sequence length; "
                "use positions='last' or align the prompts."
            )
        span = slice(None) if positions == "all" else slice(-1, None)

        deltas: list[float] = []
        for start in range(0, len(neuron_indices), batch_size):
            chunk = list(neuron_indices[start : start + batch_size])
            batch = {k: v.repeat(len(chunk), *[1] * (v.dim() - 1)) for k, v in target_enc.items()}
            inject = _batch_pole_injector(chunk, span, src_act, pole)
            patched = held.run(runner, batch, {layer: inject})
            deltas += [effect(patched[row : row + 1], target_logits) for row in range(len(chunk))]
        return deltas

    def denoise(self, clean: Inputs, corrupted: Inputs, neuron: NeuronRef, **kw) -> PatchResult:
        """Clean -> corrupted patch. ``recovery`` is the neuron's sufficiency.

        Args:
            clean: Clean prompt or encoded inputs supplying the cached activation.
            corrupted: Corrupted prompt or encoded inputs receiving the patch.
            neuron: Layer, index, and pole of the neuron to patch.
            **kw: Keyword options forwarded to :meth:`patch`.

        Returns:
            The result of :meth:`patch`.
        """
        return self.patch(clean, corrupted, neuron, **kw)

    def noise(self, clean: Inputs, corrupted: Inputs, neuron: NeuronRef, **kw) -> PatchResult:
        """Corrupted -> clean patch. ``recovery`` is the neuron's necessity.

        Args:
            clean: Clean prompt or encoded inputs receiving the patch.
            corrupted: Corrupted prompt or encoded inputs supplying the cached activation.
            neuron: Layer, index, and pole of the neuron to patch.
            **kw: Keyword options forwarded to :meth:`patch`.

        Returns:
            The result of :meth:`patch`.
        """
        return self.patch(corrupted, clean, neuron, **kw)

    def resample_ablation(
        self,
        target: Inputs,
        resample_sources: Sequence[Inputs],
        neuron: NeuronRef,
        *,
        metric: Metric | None = None,
        positions: Positions = "last",
        freeze_downstream: bool = False,
        direct_effect: bool = False,
    ) -> AblationResult:
        """Replace the neuron pole in ``target`` with its value on each resample source.

        The default metric is fixed from the *target* run, so every source is scored
        against the same token.

        Args:
            target: Prompt or encoded inputs whose neuron pole is ablated.
            resample_sources: Source prompts supplying replacement activations.
            neuron: Layer, index, and pole of the neuron to ablate.
            metric: Optional logit metric; defaults to the target top-1 token logit.
            positions: Patch ``"all"`` token positions or only the ``"last"`` position.
            freeze_downstream: Pin later MLP outputs to target values to block self-repair.
            direct_effect: Also pin later attention outputs and the final norm's scale.

        Returns:
            One patch result for each source.
        """
        if metric is None:
            target_logits = self.runner.run_with_interventions(target)
            metric = token_logit_metric(int(target_logits[0, -1].argmax()))
        results = [
            self.patch(
                src,
                target,
                neuron,
                metric=metric,
                positions=positions,
                freeze_downstream=freeze_downstream,
                direct_effect=direct_effect,
            )
            for src in resample_sources
        ]
        return AblationResult(per_source=results)
