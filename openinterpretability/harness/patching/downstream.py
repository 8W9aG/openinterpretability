"""What a patch holds fixed after the patched layer: the MLP freeze and the direct effect.

A patch at ``layer`` changes the residual stream, and later components react to that
change. Two modes hold some of them at their values from the unpatched target run:

* ``freeze_downstream``: the output of every later MLP. This blocks the erasure
  response of the later MLPs (McGrath et al., 2023). Later attention layers and the
  final norm's scale can still compensate.
* ``direct_effect``: the output of every later MLP and every later attention layer, and
  the final norm's scale (Rushing & Nanda, 2024). Then the patch changes the logits only
  through the residual stream, which is the direct effect of McGrath et al. (2023),
  Definition 3.3.

:func:`target_pass` records the held values in the target's own pass, and
:meth:`Downstream.run` runs a patched batch with them held.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from torch import nn

from openinterpretability.harness.hooks import Intervention, NeuronHookRunner, _recorders
from openinterpretability.harness.runtime.memory import loaded

_EPS_NAMES = ("eps", "variance_epsilon")  # nn.LayerNorm and Gemma; Llama and Qwen2 RMSNorm


def norm_scale(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """The scale that ``norm`` divides ``x`` by, per token: ``[..., 1]`` in float32.

    That is the standard deviation for LayerNorm and the root mean square for RMSNorm,
    each with the norm's epsilon.

    Args:
        norm: The final norm module (``nn.LayerNorm`` or an RMSNorm).
        x: The norm's input ``[batch, seq, d_model]``.

    Returns:
        The per-token scale ``[batch, seq, 1]``.

    Examples:
        >>> norm_scale(nn.LayerNorm(2, eps=0.0), torch.tensor([[[1.0, 3.0]]])).item()
        1.0
        >>> round(norm_scale(nn.Identity(), torch.tensor([[[3.0, 4.0]]])).item() ** 2, 4)
        12.5
    """
    x = x.float()
    if isinstance(norm, nn.LayerNorm):
        x = x - x.mean(-1, keepdim=True)
    eps = next((float(getattr(norm, n)) for n in _EPS_NAMES if hasattr(norm, n)), 0.0)
    return (x.pow(2).mean(-1, keepdim=True) + eps).sqrt()


def _rows(value: torch.Tensor, n: int) -> torch.Tensor:
    """``value`` with ``n`` batch rows: itself when it has them, else its one row repeated.

    Args:
        value: A recorded tensor with batch size ``n`` or 1.
        n: The batch size of the patched run.
    """
    return value if value.shape[0] == n else value.repeat(n, *[1] * (value.dim() - 1))


def _constant(value: torch.Tensor) -> Intervention:
    """An intervention that always returns ``value``.

    Args:
        value: Recorded tensor injected in place of the hooked tensor.
    """
    return lambda _out: value


@dataclass(frozen=True)
class Downstream:
    """The unpatched target's later-layer values that a patch holds fixed.

    Empty maps and no scale mean nothing is held.
    """

    mlp: dict[int, torch.Tensor] = field(default_factory=dict)  # down-projection outputs
    heads: dict[int, torch.Tensor] = field(default_factory=dict)  # attention output inputs
    scale: torch.Tensor | None = None  # the final norm's scale, [batch, seq, 1]

    def run(
        self,
        runner: NeuronHookRunner,
        batch: Mapping[str, torch.Tensor],
        interventions: Mapping[int, Intervention] | None = None,
        head_interventions: Mapping[int, Intervention] | None = None,
        dictionary_interventions: Mapping | None = None,
    ) -> torch.Tensor:
        """Run ``batch`` with the given patches and these values held. Return the logits.

        Args:
            runner: Hook runner holding the model.
            batch: Encoded inputs; each row is the target, or the target repeated.
            interventions: MLP hidden-activation patches, as for ``run_with_interventions``.
            head_interventions: Attention-head patches at the patched layer.
            dictionary_interventions: Dictionary patches at the patched layer.

        Returns:
            The patched logits ``[batch, seq, vocab]``.

        Examples:
            >>> from transformers import GPT2Config, GPT2LMHeadModel
            >>> config = GPT2Config(n_layer=2, n_embd=8, n_head=2, vocab_size=10)
            >>> runner = NeuronHookRunner(GPT2LMHeadModel(config).eval())
            >>> enc = runner.encode(torch.tensor([[1, 2, 3]]))
            >>> logits, _, held = target_pass(runner, enc, 0, direct_effect=True)
            >>> torch.allclose(held.run(runner, enc), logits, atol=1e-6)  # nothing patched
            True
        """
        n = batch["input_ids"].shape[0]
        mlp = {i: _constant(_rows(v, n)) for i, v in self.mlp.items()}
        heads = {i: _constant(_rows(v, n)) for i, v in self.heads.items()}
        heads.update(head_interventions or {})  # the patched layer is before every held one
        with _held_scale(runner, self.scale, n):
            return runner.run_with_interventions(
                batch, interventions, mlp, heads, dictionary_interventions
            )


@contextmanager
def _held_scale(runner: NeuronHookRunner, scale: torch.Tensor | None, n: int) -> Iterator[None]:
    """Hold the final norm's scale at ``scale`` for the duration of the block.

    The norm's output ``y`` becomes ``bias + (y - bias) · s(x) / scale``. That is the
    norm of the patched input ``x`` divided by the unpatched scale in place of its own.

    Args:
        runner: Hook runner holding the model.
        scale: The unpatched scale ``[batch, seq, 1]``, or ``None`` to hold nothing.
        n: The batch size of the patched run.
    """
    norm = None if scale is None else runner.final_norm()
    if norm is None:
        yield
        return
    with loaded(norm):  # streamed: the weights are real only inside this block
        bias = getattr(norm, "bias", None)
        bias = 0.0 if bias is None else bias.detach().float().clone()
    held = _rows(scale, n)

    def hold(module: nn.Module, args: tuple, output: torch.Tensor) -> torch.Tensor:
        """Rescale the norm's output by its own scale over the held one.

        Args:
            module: The final norm.
            args: Its positional inputs; the first is the residual stream.
            output: Its output.
        """
        ratio = norm_scale(module, args[0]) / held.to(output.device)
        return (bias + (output.float() - bias) * ratio).to(output.dtype)

    handle = norm.register_forward_hook(hold)
    try:
        yield
    finally:
        handle.remove()


def target_pass(
    runner: NeuronHookRunner,
    encoded: Mapping[str, torch.Tensor],
    layer: int,
    layers: Sequence[int] = (),
    *,
    freeze_downstream: bool = False,
    direct_effect: bool = False,
    after_attention: bool = False,
) -> tuple[torch.Tensor, dict[int, torch.Tensor], Downstream]:
    """One pass over the target: its logits, ``layers``' activations, and what to hold.

    One pass reads the layers once, which is what a streamed model pays for.

    Args:
        runner: Hook runner holding the model.
        encoded: Encoded target inputs.
        layer: The patched layer. Only later layers are held.
        layers: Layer indices whose MLP hidden activations are cached.
        freeze_downstream: Hold the later MLP outputs.
        direct_effect: Hold the later MLP and attention outputs and the final norm's scale.
        after_attention: The patch is on ``layer``'s attention, so ``layer``'s own MLP
            comes after it. The direct effect then holds that MLP too. The MLP freeze
            doesn't, so that its stored scores stay the same.

    Returns:
        The target's logits, ``layers``' hidden activations, and the values to hold.

    Examples:
        >>> from transformers import GPT2Config, GPT2LMHeadModel
        >>> config = GPT2Config(n_layer=2, n_embd=8, n_head=2, vocab_size=10)
        >>> runner = NeuronHookRunner(GPT2LMHeadModel(config).eval())
        >>> enc = runner.encode(torch.tensor([[1, 2, 3]]))
        >>> _, acts, held = target_pass(runner, enc, 0, [0], direct_effect=True)
        >>> list(acts), list(held.mlp), list(held.heads), tuple(held.scale.shape)
        ([0], [1], [1], (1, 3, 1))
    """
    # Choose what to hold: the mode decides which later layers, and whether the norm too.
    later = range(layer + 1, runner.n_layers)
    mlp_layers = later if freeze_downstream or direct_effect else ()
    if direct_effect and after_attention:
        mlp_layers = range(layer, runner.n_layers)
    head_layers = later if direct_effect else ()
    acts: dict[int, torch.Tensor] = {}
    held = Downstream()
    norm = runner.final_norm() if direct_effect else None
    scales: list[torch.Tensor] = []
    handle = (
        norm.register_forward_hook(lambda m, args, _out: scales.append(norm_scale(m, args[0])))
        if norm is not None
        else None
    )
    # Record it all in the target's own pass, and always remove the norm's hook.
    try:
        logits = runner.run_with_interventions(
            encoded,
            _recorders(acts, layers),
            {i: _recorder(held.mlp, i) for i in mlp_layers},
            {i: _recorder(held.heads, i) for i in head_layers},
        )
    finally:
        if handle is not None:
            handle.remove()
    return logits, acts, Downstream(held.mlp, held.heads, scales[-1] if scales else None)


def _recorder(store: dict[int, torch.Tensor], layer: int) -> Intervention:
    """An observing hook that saves a copy of its tensor in ``store[layer]``.

    Args:
        store: Where the recorded tensors go.
        layer: The key to save under.
    """

    def record(value: torch.Tensor) -> None:
        """Store a detached copy of ``value``.

        Args:
            value: The hooked tensor.
        """
        store[layer] = value.detach().clone()

    return record
