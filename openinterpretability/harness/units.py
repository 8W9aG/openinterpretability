"""What "strength" means for each kind of auditable unit, so one protocol covers them all.

Every measurement in an audit reads one non-negative strength per token: the scan's
top examples, probes, counterfactual Δ, held-out windows. A unit supplies it, and the
ablation the lookahead profile uses:

* An MLP neuron pole: its pole strength. Ablation zeroes the pole.
* An attention head: ``|W_O (z_t − z̄)|``. This is the distance between its write to the
  residual stream and its mean write over the scan. z̄ is stored in
  :class:`~openinterpretability.core.schemas.HeadProfile`. Ablation replaces z with z̄ (mean
  ablation). So strength is exactly how far ablating the head moves the residual.
* A superposition: the positive part of its unit direction over one layer's neurons. It is
  scanned and ablated as latent 0 of an in-memory dictionary
  (:mod:`openinterpretability.harness.superpositions`).
* A dictionary feature: its latent's activation ``a_f`` (non-negative). Ablation removes
  its write ``a_f · W_dec[f]`` from the MLP output, or from the residual stream for a
  residual-stream SAE. The dictionary's error and every other latent stay as they were.

A unit with a *first-token floor* (protocol 0.8) is not measured at a text's first
token. The first token has no context and is the attention sink. Some early-layer units
sit above their line there whatever the token, so every probe would fire. A unit
has the floor if it is active at the first position on at least half the vocabulary
(:func:`openinterpretability.harness.scanning.scan.first_position_share`). A prompt's peak is then
over
its other tokens (``skip_first``). Every other unit is measured at every token, so one
that detects *which* token opens a text can still be audited.

The raw write norm ``|W_O z_t|`` would not do. Most heads write a sizeable resting
vector, often while attending to the first token. So in GPT-2 small, an induction head's
median token sits at a quarter of its maximum. Half of all text would count as "active".
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from openinterpretability.core.schemas import (
    ComponentIdentifier,
    DictionaryProfile,
    FeatureIdentifier,
    HeadIdentifier,
    NeuronIdentifier,
    SuperpositionIdentifier,
)
from openinterpretability.harness.dictionaries import Dictionary, load_dictionary
from openinterpretability.harness.hooks import Inputs, NeuronHookRunner, ablate_head, ablate_pole
from openinterpretability.harness.sites import dictionary_io


@dataclass(frozen=True)
class NeuronUnit:
    """An MLP neuron pole as an auditable unit."""

    ident: NeuronIdentifier
    skip_first: bool = False

    def strengths(self, runner: NeuronHookRunner, inputs: Inputs) -> torch.Tensor:
        """Per-token pole strength ``[batch, seq]``.

        Args:
            runner: Model runner that evaluates the forward pass.
            inputs: Text, sequence of texts, or tokenized batch to measure.

        Returns:
            Tensor of shape ``[batch, seq]`` holding the pole's non-negative strengths.

        Examples:
            >>> from types import SimpleNamespace
            >>> runner = SimpleNamespace(neuron_activations=lambda *a: torch.tensor([[0.5, 2.0]]))
            >>> ident = NeuronIdentifier(model_name="m", layer=0, neuron_idx=1, pole="positive")
            >>> NeuronUnit(ident).strengths(runner, "hi").tolist()
            [[0.5, 2.0]]
        """
        ident = self.ident
        return runner.neuron_activations(inputs, ident.layer, ident.neuron_idx, ident.pole)

    def ablation(self, runner: NeuronHookRunner) -> dict[str, Mapping[int, Any]]:  # noqa: ARG002
        """``run_with_interventions`` keyword arguments that zero the pole.

        Every unit kind's ``ablation`` takes the runner. A pole doesn't need it.

        Args:
            runner: Unused model runner, accepted for the shared unit interface.

        Returns:
            Keyword-argument mapping with ``"interventions"`` keyed by the unit's layer.

        Examples:
            >>> ident = NeuronIdentifier(model_name="m", layer=2, neuron_idx=1, pole="positive")
            >>> list(NeuronUnit(ident).ablation(None)["interventions"])
            [2]
        """
        ident = self.ident
        return {"interventions": {ident.layer: ablate_pole(ident.neuron_idx, ident.pole)}}


@dataclass(frozen=True)
class HeadUnit:
    """An attention head as an auditable unit, with the mean output that defines its strength."""

    ident: HeadIdentifier
    mean_output: tuple[float, ...]
    skip_first: bool = False
    floor: float | None = None  # HeadProfile.strength_floor (protocol 0.10)

    def strengths(self, runner: NeuronHookRunner, inputs: Inputs) -> torch.Tensor:
        """Per-token ``|W_O (z − z̄)|``, less the floor if any, ``[batch, seq]``.

        Args:
            runner: Model runner that evaluates the forward pass.
            inputs: Text, sequence of texts, or tokenized batch to measure.

        Returns:
            Tensor of shape ``[batch, seq]`` holding the head's non-negative strengths.

        Examples:
            >>> from types import SimpleNamespace
            >>> runner = SimpleNamespace(
            ...     head_outputs=lambda inp, layer: torch.tensor([[[[3.0, 4.0]]]]),
            ...     head_output_weights=lambda layer, idx: torch.eye(2),
            ... )
            >>> ident = HeadIdentifier(model_name="m", layer=0, head_idx=0)
            >>> HeadUnit(ident, mean_output=(0.0, 0.0)).strengths(runner, "hi").tolist()
            [[5.0]]
        """
        z = runner.head_outputs(inputs, self.ident.layer)[..., self.ident.head_idx, :]
        return above_floor(head_strength(runner, self.ident, z, self.mean_output), self.floor)

    def ablation(self, runner: NeuronHookRunner) -> dict[str, Mapping[int, Any]]:
        """``run_with_interventions`` keyword arguments that mean-ablate the head.

        Args:
            runner: Model runner providing the device and head dimension.

        Returns:
            Keyword-argument mapping with ``"head_interventions"`` keyed by the head's layer.

        Examples:
            >>> from types import SimpleNamespace
            >>> runner = SimpleNamespace(device=torch.device("cpu"), head_dim=lambda layer: 2)
            >>> ident = HeadIdentifier(model_name="m", layer=1, head_idx=0)
            >>> list(HeadUnit(ident, mean_output=(0.0, 0.0)).ablation(runner)["head_interventions"])
            [1]
        """
        ident = self.ident
        mean = torch.tensor(self.mean_output, device=runner.device)
        fn = ablate_head(ident.head_idx, runner.head_dim(ident.layer), mean)
        return {"head_interventions": {ident.layer: fn}}


@dataclass(frozen=True)
class FeatureUnit:
    """A dictionary feature as an auditable unit, with its pinned dictionary."""

    ident: FeatureIdentifier
    profile: DictionaryProfile
    skip_first: bool = False

    def dictionary(self, runner: NeuronHookRunner) -> Dictionary:
        """The feature's dictionary, loaded on the runner's device.

        Args:
            runner: Model runner whose device holds the loaded dictionary.

        Returns:
            Loaded :class:`Dictionary` placed on ``runner.device``.

        Examples:
            >>> from types import SimpleNamespace
            >>> mp = getfixture("monkeypatch")
            >>> mp.setattr(
            ...     "openinterpretability.harness.units.load_dictionary", lambda p, d: "dict"
            ... )
            >>> ident = FeatureIdentifier(model_name="m", layer=0, dictionary="d", feature_idx=0)
            >>> unit = FeatureUnit(ident, profile=SimpleNamespace())
            >>> unit.dictionary(SimpleNamespace(device="cpu"))
            'dict'
        """
        return load_dictionary(self.profile, runner.device)

    def strengths(self, runner: NeuronHookRunner, inputs: Inputs) -> torch.Tensor:
        """Per-token latent activation ``[batch, seq]``.

        Args:
            runner: Model runner that evaluates the forward pass.
            inputs: Text, sequence of texts, or tokenized batch to measure.

        Returns:
            Tensor of shape ``[batch, seq]`` holding the latent's activations.

        Examples:
            >>> from types import SimpleNamespace
            >>> mp = getfixture("monkeypatch")
            >>> fake = SimpleNamespace(feature=lambda x, f: x[..., f])
            >>> mp.setattr("openinterpretability.harness.units.load_dictionary", lambda p, d: fake)
            >>> mp.setattr(
            ...     "openinterpretability.harness.units.dictionary_io",
            ...     lambda *a: (torch.tensor([[[1.5]]]), None),
            ... )
            >>> ident = FeatureIdentifier(model_name="m", layer=0, dictionary="d", feature_idx=0)
            >>> prof = SimpleNamespace(input_site="resid_mid")
            >>> FeatureUnit(ident, prof).strengths(SimpleNamespace(device="cpu"), "hi").tolist()
            [[1.5]]
        """
        x, _ = dictionary_io(runner, inputs, self.ident.layer, self.profile.input_site)
        return self.dictionary(runner).feature(x, self.ident.feature_idx)

    def ablation(self, runner: NeuronHookRunner) -> dict[str, Mapping[int, Any]]:
        """``run_with_interventions`` keyword arguments that remove the latent's write.

        Args:
            runner: Model runner used to load the dictionary on its device.

        Returns:
            Keyword-argument mapping with ``"dictionary_interventions"`` keyed by the layer.

        Examples:
            >>> from types import SimpleNamespace
            >>> mp = getfixture("monkeypatch")
            >>> fake = SimpleNamespace(steps=torch.ones(1, 2), feature=lambda x, f: x[..., 0])
            >>> mp.setattr("openinterpretability.harness.units.load_dictionary", lambda p, d: fake)
            >>> ident = FeatureIdentifier(model_name="m", layer=0, dictionary="d", feature_idx=0)
            >>> prof = SimpleNamespace(input_site="resid_mid")
            >>> site, _ = FeatureUnit(ident, prof).ablation(SimpleNamespace(device="cpu"))[
            ...     "dictionary_interventions"
            ... ][0]
            >>> site
            'resid_mid'
        """
        dictionary, f = self.dictionary(runner), self.ident.feature_idx
        step = dictionary.steps[f]

        def ablate(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            """Subtract this latent's decoder write from the site output.

            Args:
                x: Activation tensor at the dictionary input site.
                out: Site output tensor to adjust in place of the feature write.
            """
            moved = -dictionary.feature(x, f).unsqueeze(-1) * step
            return out + dictionary.write(x, moved).to(out.dtype)

        return {"dictionary_interventions": {self.ident.layer: (self.profile.input_site, ablate)}}


Unit = NeuronUnit | HeadUnit | FeatureUnit


def head_strength(
    runner: NeuronHookRunner, ident: HeadIdentifier, z: torch.Tensor, mean_output
) -> torch.Tensor:
    """``|W_O (z − z̄)|`` over the last dimension of ``z`` (one head's outputs).

    Args:
        runner: Model runner supplying the head's output projection weights.
        ident: Head identifier naming the layer and head index.
        z: Per-token head output vectors before ``W_O``.
        mean_output: Mean head output vector ``z̄`` over the scan corpus.

    Returns:
        Per-token Euclidean norm of the head's centred residual write.

    Examples:
        >>> from types import SimpleNamespace
        >>> runner = SimpleNamespace(head_output_weights=lambda layer, idx: torch.eye(2))
        >>> ident = HeadIdentifier(model_name="m", layer=0, head_idx=0)
        >>> head_strength(runner, ident, torch.tensor([[3.0, 4.0]]), (0.0, 0.0)).tolist()
        [5.0]
    """
    w_o = runner.head_output_weights(ident.layer, ident.head_idx).float()
    mean = torch.as_tensor(mean_output, dtype=torch.float32, device=z.device)
    return ((z.float() - mean) @ w_o.T.to(z.device)).norm(dim=-1)


def above_floor(strength: torch.Tensor, floor: float | None) -> torch.Tensor:
    """``max(0, strength − floor)``, or ``strength`` with no floor (protocol 0.10, #4523).

    Args:
        strength: Raw non-negative per-token strength tensor.
        floor: Resting floor to subtract, or ``None`` when no floor applies.

    Returns:
        Floored strength tensor clamped at ``0.0``, or ``strength`` unchanged when ``floor`` is
        ``None``.

    Examples:
        >>> above_floor(torch.tensor([0.5, 2.5]), 1.0).tolist()
        [0.0, 1.5]
    """
    return strength if floor is None else (strength - floor).clamp(min=0.0)


def unit_of(
    ident: ComponentIdentifier,
    head_profile=None,
    dictionary_profile=None,
    skip_first=False,
    superposition_profile=None,
) -> Unit:
    """Return the unit that ``ident`` names.

    A head, a feature or a superposition needs the profile that defines its strength.

    Args:
        ident: Component identifier for a neuron pole, head, feature, or superposition.
        head_profile: Profile supplying mean output and floor for a head unit.
        dictionary_profile: Pinned dictionary profile for a feature unit.
        skip_first: Whether to omit the first token when measuring peak strength.
        superposition_profile: Direction profile for a superposition unit.

    Returns:
        Auditable unit instance matching ``ident``.

    Raises:
        ValueError: When a head, feature, or superposition identifier lacks its required profile.

    Examples:
        >>> ident = NeuronIdentifier(model_name="m", layer=0, neuron_idx=2, pole="positive")
        >>> isinstance(unit_of(ident), NeuronUnit)
        True
    """
    if isinstance(ident, SuperpositionIdentifier):
        from openinterpretability.harness.superpositions import SuperpositionUnit

        if superposition_profile is None:
            raise ValueError(f"{ident} has no superposition profile, so its strength is undefined")
        return SuperpositionUnit(ident, superposition_profile, skip_first)
    if isinstance(ident, HeadIdentifier):
        if head_profile is None:
            raise ValueError(f"{ident} has no head profile, so its strength is undefined")
        return HeadUnit(ident, tuple(head_profile.mean_output), skip_first,
                        head_profile.strength_floor)  # fmt: skip
    if isinstance(ident, FeatureIdentifier):
        if dictionary_profile is None:
            raise ValueError(f"{ident} has no dictionary profile, so its strength is undefined")
        return FeatureUnit(ident, dictionary_profile, skip_first)
    return NeuronUnit(ident, skip_first)


def submission_unit(submission) -> Unit:
    """Return the unit that a submission, scan evidence or scoring task is about.

    A record from before protocol 0.8 has no ``first_token_floor``, and is measured at
    every token.

    Args:
        submission: Submission, scan evidence, or scoring task holding the identifier and profiles.

    Returns:
        Auditable unit configured with ``submission``'s profiles and first-token floor setting.

    Examples:
        >>> from types import SimpleNamespace
        >>> ident = NeuronIdentifier(model_name="m", layer=0, neuron_idx=2, pole="positive")
        >>> sub = SimpleNamespace(identifier=ident, head_profile=None, dictionary_profile=None)
        >>> submission_unit(sub).skip_first
        False
    """
    floor = bool(getattr(submission, "first_token_floor", None))
    return unit_of(
        submission.identifier,
        submission.head_profile,
        submission.dictionary_profile,
        floor,
        getattr(submission, "superposition_profile", None),
    )


def peak_strength(runner: NeuronHookRunner, unit: Unit, text: str) -> float | None:
    """Return the peak strength of ``text`` over its measured tokens.

    ``None`` when it has none: one token, for a unit that skips the first.

    Args:
        runner: Model runner that evaluates ``text``.
        unit: Auditable unit whose per-token strength is measured.
        text: Input text to score.

    Returns:
        Maximum measured token strength as a float, or ``None`` when no measured token exists.

    Examples:
        >>> from types import SimpleNamespace
        >>> runner = SimpleNamespace(neuron_activations=lambda *a: torch.tensor([[1.0, 3.0]]))
        >>> ident = NeuronIdentifier(model_name="m", layer=0, neuron_idx=0, pole="positive")
        >>> peak_strength(runner, NeuronUnit(ident), "a b")
        3.0
    """
    strengths = unit.strengths(runner, text)[0][int(unit.skip_first) :]
    return float(strengths.max()) if strengths.numel() else None


def max_strength(runner: NeuronHookRunner, unit: Unit, text: str) -> float:
    """:func:`peak_strength`, for a text that must have a measured token.

    Args:
        runner: Model runner that evaluates ``text``.
        unit: Auditable unit whose per-token strength is measured.
        text: Input text that must contain at least one measured token.

    Returns:
        Maximum measured token strength as a float.

    Raises:
        ValueError: When ``text`` has no measured token after applying ``unit.skip_first``.

    Examples:
        >>> from types import SimpleNamespace
        >>> runner = SimpleNamespace(neuron_activations=lambda *a: torch.tensor([[1.0, 3.0]]))
        >>> ident = NeuronIdentifier(model_name="m", layer=0, neuron_idx=0, pole="positive")
        >>> max_strength(runner, NeuronUnit(ident), "a b")
        3.0
    """
    peak = peak_strength(runner, unit, text)
    if peak is None:
        raise ValueError(
            f"{text!r} is one token, and {unit.ident} is not measured at the first token "
            "(it has a first-token floor), so use two or more"
        )
    return peak


def attn_implementation(ident: ComponentIdentifier) -> str | None:
    """Return the attention implementation to load the model with: ``"eager"`` for a head.

    SDPA and flash attention return no patterns. Every measurement of a head experiment
    should run the same attention kernel.

    Args:
        ident: Component identifier determining whether eager attention is needed.

    Returns:
        ``"eager"`` for an attention head identifier, else ``None``.

    Examples:
        >>> attn_implementation(HeadIdentifier(model_name="m", layer=0, head_idx=1))
        'eager'
    """
    return "eager" if isinstance(ident, HeadIdentifier) else None
