"""The hooks that ablate or clamp one neuron pole or one dictionary latent, row by row."""

from __future__ import annotations

import torch

from openinterpretability.harness.hooks import NeuronHookRunner, isolate_pole
from openinterpretability.harness.units import FeatureUnit, NeuronUnit


def neuron_steer_hook(
    unit: NeuronUnit, ablate: torch.Tensor, clamp: torch.Tensor, clamped: torch.Tensor
):
    """Build an MLP activation hook that ablates or clamps one neuron pole per batch row.

    Args:
        unit: Target neuron pole unit to steer.
        ablate: Boolean mask ``[batch]`` selecting rows whose pole is ablated.
        clamp: Non-negative clamp strengths ``[batch]`` (NaN where not clamped).
        clamped: Boolean mask ``[batch]`` marking rows with finite clamp values.

    Returns:
        The hook, mapping the MLP activation to the steered one.

    Examples:
        >>> from openinterpretability.core.schemas import NeuronIdentifier
        >>> ident = NeuronIdentifier(model_name="m", layer=0, neuron_idx=0, pole="positive")
        >>> hook = neuron_steer_hook(
        ...     NeuronUnit(ident), torch.tensor([False]), torch.tensor([3.0]), torch.tensor([True])
        ... )
        >>> hook(torch.tensor([[[1.0, 1.0]]])).tolist()
        [[[3.0, 1.0]]]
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


def latent_steer_hook(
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

    Returns:
        The hook, mapping the dictionary input and output to the steered output.

    Examples:
        >>> from types import SimpleNamespace
        >>> dictionary = SimpleNamespace(
        ...     steps=torch.tensor([[1.0, 0.0]]), feature=lambda x, f: x[..., 0],
        ...     write=lambda x, moved: moved,
        ... )
        >>> unit = SimpleNamespace(
        ...     dictionary=lambda runner: dictionary, ident=SimpleNamespace(feature_idx=0)
        ... )
        >>> hook = latent_steer_hook(
        ...     None, unit, torch.tensor([False]), torch.tensor([5.0]), torch.tensor([True])
        ... )
        >>> hook(torch.tensor([[[2.0, 0.0]]]), torch.zeros(1, 1, 2)).tolist()
        [[[3.0, 0.0]]]
    """
    dictionary, f = unit.dictionary(runner), unit.ident.feature_idx
    step = dictionary.steps[f]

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
        moved = (target - a).unsqueeze(-1) * step
        return out + dictionary.write(x, moved).to(out.dtype)

    return steer_latent
