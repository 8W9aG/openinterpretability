"""Prove from the weights that a neuron pole can't fire on any input.

A scan that never sees a pole fire shows only that the corpus doesn't make it fire. This
module gives a proof. The norm before the MLP puts the MLP input on a ball:

- LayerNorm: ``γ⊙ẑ + β``, where ``ẑ`` has mean 0 and ``‖ẑ‖ < √d``.
- RMSNorm: ``γ⊙x̂``, where ``‖x̂‖ < √d``.

So a neuron's pre-activation ``h = w·input + b`` lies in ``(c − R, c + R)``.

- LayerNorm: ``c = w·β + b`` and ``R = √d·‖centred(w⊙γ)‖``.
- RMSNorm: ``c = b`` and ``R = √d·‖w⊙γ‖``.

Take an ungated MLP with a sign-preserving activation (GELU, SiLU). Its positive pole
fires only when ``h > 0``, and its negative pole only when ``h < 0``. So
``c + R ≤ 0`` proves the positive pole dead, and ``c − R ≥ 0`` proves the negative pole
dead. With ReLU, the negative pole is always dead.

A gated MLP (SwiGLU) multiplies two reads, so the sign of the product is free on a ball.
Its pole is proven dead only when a read is exactly zero and the MLP has no bias.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from openinterpretability.core.identifiers import NeuronIdentifier
from openinterpretability.harness.hooks import NeuronHookRunner, _try_path
from openinterpretability.harness.readouts.wiring import MLP_READ_PATHS, _matrix
from openinterpretability.harness.runtime.memory import loaded

# Activations whose output has the sign of their input: f(h) > 0 iff h > 0, f(h) < 0 iff
# h < 0. ReLU is apart: it is never negative.
SIGN_PRESERVING = {
    "gelu",
    "gelu_new",
    "gelu_fast",
    "gelu_pytorch_tanh",
    "quick_gelu",
    "silu",
    "swish",
}
RELU = "relu"
# The bound must clear 0 by this share of its scale, so float64 rounding can't prove it.
MARGIN = 1e-9


@dataclass(frozen=True)
class DeadProof:
    """The result of the weight check on one neuron pole."""

    proven: bool
    # The largest value of h (positive pole) or −h (negative pole) that any input can
    # give, with the margin added. None when the proof doesn't use a bound.
    bound: float | None
    reason: str


def _activation(runner: NeuronHookRunner) -> str | None:
    """Return the model's configured MLP activation name, or ``None``.

    Args:
        runner: Hook runner holding the target model and its configuration.
    """
    config = getattr(runner.model, "config", None)
    name = getattr(config, "activation_function", None) or getattr(config, "hidden_act", None)
    return name if isinstance(name, str) else None


def _is_rms(norm: nn.Module) -> bool:
    """Return whether ``norm`` is an RMSNorm that scales by ``weight``.

    Gemma's RMSNorm scales by ``1 + weight``, so this function returns False for it.

    Args:
        norm: Normalization module before the MLP.
    """
    name = type(norm).__name__
    return name.endswith("RMSNorm") and not name.startswith("Gemma")


def _reads(runner: NeuronHookRunner, layer: int) -> dict[str, nn.Module]:
    """Return the MLP input projection modules for ``layer``, keyed by role.

    Args:
        runner: Hook runner holding the transformer blocks.
        layer: Zero-based transformer layer index.
    """
    block = runner.layers[layer]
    for paths in MLP_READ_PATHS:
        modules = {c: _try_path(block, p) for c, p in paths.items()}
        if all(isinstance(m, nn.Module) for m in modules.values()):
            return modules
    return {}


def _range(norm: nn.Module, proj: nn.Module, neuron: int) -> tuple[float, float] | None:
    """Return ``(c, R)`` such that pre-activation lies in ``(c − R, c + R)``.

    Args:
        norm: Normalization module before the MLP.
        proj: Input projection module that feeds the MLP activation.
        neuron: Zero-based neuron index inside ``proj``.
    """
    w = _matrix(proj)[neuron].double().cpu()
    with loaded(proj), loaded(norm):  # streamed: the weights are real only inside this block
        bias = getattr(proj, "bias", None)
        b = float(bias.detach()[neuron]) if bias is not None else 0.0
        gain = getattr(norm, "weight", None)
        v = w * gain.detach().double().cpu() if gain is not None else w
        shift = getattr(norm, "bias", None)
        shift = shift.detach().double().cpu() if shift is not None else None
    if isinstance(norm, nn.LayerNorm):
        c = b + (float(w @ shift) if shift is not None else 0.0)
        return c, math.sqrt(v.numel()) * float((v - v.mean()).norm())
    if _is_rms(norm):
        return b, math.sqrt(v.numel()) * float(v.norm())
    return None


def prove_dead(runner: NeuronHookRunner, ident: NeuronIdentifier) -> DeadProof:
    """Check whether no input can make ``ident``'s pole fire.

    Args:
        runner: Hook runner holding the target model.
        ident: Neuron pole identifier specifying the layer, neuron, and pole.

    Returns:
        :class:`DeadProof` stating whether the pole is proven dead and its upper bound.

    Examples:
        >>> from types import SimpleNamespace
        >>> block = SimpleNamespace(fc1=nn.Linear(2, 1))
        >>> model = SimpleNamespace(config=SimpleNamespace(activation_function="relu"))
        >>> runner = SimpleNamespace(
        ...     model=model, layers=[block], mlp_norm=lambda i: nn.LayerNorm(2)
        ... )
        >>> ident = NeuronIdentifier(model_name="m", layer=0, neuron_idx=0, pole="negative")
        >>> prove_dead(runner, ident)
        DeadProof(proven=True, bound=None, reason='ReLU is never negative')
    """
    act, reads = _activation(runner), _reads(runner, ident.layer)
    if set(reads) == {"in"}:
        if act == RELU and ident.pole == "negative":
            return DeadProof(True, None, "ReLU is never negative")
        if act not in SIGN_PRESERVING and act != RELU:
            return DeadProof(False, None, f"no bound for the activation {act!r}")
        norm = runner.mlp_norm(ident.layer)
        span = _range(norm, reads["in"], ident.neuron_idx)
        if span is None:
            return DeadProof(False, None, f"no bound for the norm {type(norm).__name__}")
        c, r = span
        # Add MARGIN * (|c| + r) so float64 rounding cannot falsely prove a borderline pole dead.
        bound = (c + r if ident.pole == "positive" else r - c) + MARGIN * (abs(c) + r)
        return DeadProof(bound <= 0, bound, f"pre-activation in ({c - r:.4g}, {c + r:.4g})")
    if set(reads) == {"gate", "up"}:
        if any(getattr(m, "bias", None) is not None for m in reads.values()):
            return DeadProof(False, None, "no bound for a gated MLP with biases")
        rows = [_matrix(m)[ident.neuron_idx] for m in reads.values()]
        if any(not torch.any(row) for row in rows):
            return DeadProof(True, 0.0, "a read of the gated MLP is zero")
        return DeadProof(False, None, "a gated MLP's pole is proven dead only by a zero read")
    return DeadProof(False, None, "MLP input projection not found")


# The tolerance above an activation's floor that a scan may read, as a share of it.
# A bfloat16 scan can round GELU's floor of 0.17004 up to 0.1709, which is 0.5% more.
FLOOR_TOLERANCE = 0.01


def negative_pole_ceiling(runner: NeuronHookRunner, layer: int) -> float | None:
    """Return the largest strength that a negative pole of ``layer`` can have, or ``None``.

    In an ungated MLP the negative pole is ``−f(h)``, so it can't exceed ``−min f``.
    For GELU that is about 0.170, and for ReLU it is 0. A gated MLP multiplies two
    reads, so its poles have no such ceiling (#4581).

    Args:
        runner: Hook runner holding the target model.
        layer: Zero-based transformer layer index.

    Returns:
        Maximum negative-pole strength with tolerance, or None when unbounded.

    Examples:
        >>> from types import SimpleNamespace
        >>> block = SimpleNamespace(fc1=nn.Linear(2, 1))
        >>> model = SimpleNamespace(config=SimpleNamespace(activation_function="gelu"))
        >>> runner = SimpleNamespace(model=model, layers=[block])
        >>> round(negative_pole_ceiling(runner, 0), 3)
        0.172
    """
    from transformers.activations import ACT2FN

    act = _activation(runner)
    if set(_reads(runner, layer)) != {"in"} or act not in SIGN_PRESERVING | {RELU}:
        return None
    with torch.no_grad():
        floor = float(ACT2FN[act](torch.linspace(-20, 0, 200_001, dtype=torch.float64)).min())
    return -floor * (1 + FLOOR_TOLERANCE)
