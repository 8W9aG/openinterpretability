"""A unit's wiring from activations, at the peaks of prompts where it fires.

Upstream, it uses attribution patching (Syed et al., 2023). Downstream, it removes the
unit's write from each later unit's input. :class:`~openinterpretability.core.wiring.Wiring`
defines each number. The unit is described as in
:mod:`openinterpretability.harness.readouts.wiring`.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress

import torch

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.core.wiring import Wiring
from openinterpretability.harness.hooks import NeuronHookRunner, _StopForward
from openinterpretability.harness.readouts.wiring import (
    PRE_ATTN_NORM_PATHS,
    QKV,
    Target,
    _attn_read_point,
    _downstream_layers,
    _has_attention,
    _head_outputs,
    _mlp_activations,
    _mlp_outputs,
    _mlp_read_point,
    _norm,
    _project,
    _qkv_modules,
    _top,
    _upstream_layers,
    parallel_residual,
    target_of,
)
from openinterpretability.harness.readouts.wiring_helpers import _scale_hooks
from openinterpretability.harness.units import Unit


def _keep_hook(store: dict[int, torch.Tensor], i: int, out: bool = False):
    """Return a hook that stores layer ``i``'s detached float32 tensor in ``store``.

    Args:
        store: Mapping receiving the captured tensor under layer key ``i``.
        i: Zero-based transformer layer index used as the key in ``store``.
        out: When True, build a forward hook capturing module output; else a pre-hook.
    """
    if out:  # a decoder layer may return a tuple whose first item is the residual
        return lambda _m, _a, o: store.__setitem__(
            i, (o[0] if isinstance(o, tuple) else o).detach().float()
        )
    return lambda _m, args: store.__setitem__(i, args[0].detach().float())


def _keep_input_hook(store: dict[int, torch.Tensor], i: int):
    """Return a pre-hook accepting positional or ``hidden_states`` keyword input.

    Args:
        store: Mapping receiving the captured tensor under layer key ``i``.
        i: Zero-based transformer layer index used as the key in ``store``.
    """
    return lambda _m, args, kw: store.__setitem__(
        i, (args[0] if args else kw["hidden_states"]).detach().float()
    )


def _stop_forward(*_) -> None:
    """Stop the forward pass early after the deepest hooked layer runs.

    Args:
        _: Unused hook arguments passed by PyTorch.
    """
    raise _StopForward


def _capture_and_stop(z: list[torch.Tensor]):
    """Return a pre-hook that appends the first input tensor to ``z`` and stops forward.

    Args:
        z: List receiving the captured input tensor before ``_StopForward`` is raised.
    """

    def capture(_m, args) -> None:
        """Record the module's first input tensor and abort the remaining forward pass.

        Args:
            _m: Hooked module, unused.
            args: Positional input tuple passed to the hooked module.
        """
        z.append(args[0])
        raise _StopForward

    return capture


def _norm_without_delta(norm, delta: torch.Tensor, state: dict):
    """Return a pre-hook that caches ``norm`` evaluated with ``delta`` removed.

    Args:
        norm: Pre-attention norm module being hooked.
        delta: Residual-stream write to subtract from the norm's input.
        state: Mutable dict holding the cached normed tensor and recursion guard.
    """

    def before(_m, args, kw) -> None:
        """Evaluate ``norm`` without ``delta`` once per pass and cache the result.

        Args:
            _m: Hooked module, unused.
            args: Positional input tuple whose first item may be the residual stream.
            kw: Keyword arguments that may carry ``hidden_states``.
        """
        # Guard against re-entering this hook when calling ``norm`` on the modified input.
        if not state.get("busy"):
            state["busy"] = True
            try:
                hidden = args[0] if args else kw["hidden_states"]
                shifted = hidden - delta.to(hidden.dtype)
                state["normed"] = shifted if norm is None else norm(shifted)
            finally:
                state["busy"] = False

    return before


def _swap_channel(module, part, state: dict):
    """Return a forward hook replacing one QKV channel using ``state["normed"]``.

    Args:
        module: Separate or fused QKV projection module being hooked.
        part: Slice or index selecting the channel in a fused projection, or ``None``.
        state: Mutable dict holding the cached ``"normed"`` input tensor.
    """

    def swap(_m, _args, out):
        """Replace the target channel's projection output with the modified read.

        Args:
            _m: Hooked projection module, unused.
            _args: Positional input tuple passed to the projection, unused.
            out: Clean projection output tensor to replace or patch.
        """
        alt = _project(module, state["normed"])
        if part is None:
            return alt
        out = out.clone()
        out[..., part] = alt[..., part]
        return out

    return swap


def _clean_pass(runner, t: Target, encoded, attention: bool) -> dict:
    """One forward pass keeping what both directions need, all float32 ``[b, seq, ...]``.

    The pass stops after the deepest layer it reads, so it computes no logits.

    Args:
        runner: Model runner used to execute the clean forward pass.
        t: Wiring target specifying the read site and layer.
        encoded: Tokenized batch dictionary passed to ``runner.forward``.
        attention: Whether to also capture attention head inputs and pre-``W_O`` outputs.
    """
    up_n, up_h = _upstream_layers(t, parallel_residual(runner))
    down_n, down_h = _downstream_layers(runner, t)
    cap = {"acts": {}, "z": {}, "mlp_in": {}, "attn_in": {}, "mlp_scale": {}, "attn_scale": {}}
    hooks = [(runner.down_proj(i), _keep_hook(cap["acts"], i)) for i in {*up_n, t.layer}]
    hooks += [
        (_mlp_read_point(runner, i), _keep_hook(cap["mlp_in"], i)) for i in {*down_n, t.layer}
    ]
    hooks += _scale_hooks({*up_n, t.layer}, runner.mlp_write_norm, cap["mlp_scale"])
    if attention:
        hooks += [(runner.attn_out(i), _keep_hook(cap["z"], i)) for i in {*up_h, *down_h, t.layer}]
        hooks += _scale_hooks({*up_h, *down_h, t.layer}, runner.attn_write_norm, cap["attn_scale"])
    handles = [m.register_forward_pre_hook(fn) for m, fn in hooks]
    if attention:
        handles += [
            _attn_read_point(runner, i).register_forward_pre_hook(
                _keep_input_hook(cap["attn_in"], i), with_kwargs=True
            )
            for i in {*down_h, t.layer}
        ]
    written: dict[int, torch.Tensor] = {}  # the read of a unit reading its layer's output
    if t.site in ("mlp_out", "resid_post"):
        module = runner.mlp_write(t.layer) if t.site == "mlp_out" else runner.layers[t.layer]
        handles.append(module.register_forward_hook(_keep_hook(written, t.layer, out=True)))
    deepest = max({*up_n, *up_h, *down_n, *down_h, t.layer})
    handles.append(runner.layers[deepest].register_forward_hook(_stop_forward))
    try:
        with torch.no_grad(), suppress(_StopForward):
            runner.forward(encoded)
    finally:
        for h in handles:
            h.remove()
    reads = {"mlp_in": cap["mlp_in"], "attn_in": cap["attn_in"]}
    cap["read"] = reads.get(t.site, written)[t.layer]
    return cap


def _head_strength(runner, t: Target, encoded, x: torch.Tensor) -> torch.Tensor:
    """A head's strength ``[b, seq]`` with its layer's attention input replaced by ``x``.

    Args:
        runner: Model runner executing the partial forward pass through attention.
        t: Head wiring target carrying the layer, head index, ``W_O``, and mean output.
        encoded: Tokenized batch dictionary passed to ``runner.forward``.
        x: Replacement residual-stream tensor injected at the layer's attention input.
    """
    z: list[torch.Tensor] = []
    # Cast ``x`` to the layer's dtype and stop at ``attn_out`` so autograd flows cleanly.
    handles = [
        _attn_read_point(runner, t.layer).register_forward_pre_hook(
            lambda _m, args, kw: (
                ((x.to(args[0].dtype), *args[1:]), kw)
                if args
                else (args, {**kw, "hidden_states": x.to(kw["hidden_states"].dtype)})
            ),
            with_kwargs=True,
        ),
        runner.attn_out(t.layer).register_forward_pre_hook(_capture_and_stop(z)),
    ]
    try:
        with suppress(_StopForward):
            runner.forward(encoded)
    finally:
        for h in handles:
            h.remove()
    out = z[-1].reshape(*z[-1].shape[:-1], runner.n_heads, -1)[..., t.head, :].float()
    # The strength's own W_O: ``t.write`` has a post-attention norm's gain on it.
    w_o = runner.head_output_weights(t.layer, t.head).float().to(out.device)
    return ((out - t.mean_output.to(out.device)) @ w_o.T).norm(dim=-1)


def _downstream_head_effects(runner, encoded, cap, delta, layer, peaks) -> torch.Tensor:
    """Return ``[b, n_heads, 3]``: how far each head's write at the peak moves.

    It moves when ``delta`` is removed from what the head's ``q``, ``k`` or ``v`` reads,
    one channel at a time.

    Args:
        runner: Model runner executing the patched attention passes.
        encoded: Tokenized batch dictionary for the firing prompts.
        cap: Clean-pass capture mapping containing clean ``"z"`` outputs for ``layer``.
        delta: Target unit's residual-stream write tensor for the firing prompts.
        layer: Zero-based downstream transformer layer index.
        peaks: Peak token position for each firing prompt in the batch.
    """
    modules = _qkv_modules(runner.layers[layer], runner.n_heads)
    w_o = _head_outputs(runner, layer)  # [n, d, hd]
    rows = torch.arange(len(peaks))
    clean = cap["z"][layer][rows, peaks].reshape(len(peaks), runner.n_heads, -1)
    scale = cap.get("attn_scale", {}).get(layer)
    at_peak = None if scale is None else scale[rows, peaks]
    effects = []
    for c in QKV:
        module, part = modules[c]
        z = _z_without(runner, layer, module, part, delta, encoded)
        changed = z[rows, peaks].reshape(len(peaks), runner.n_heads, -1)
        moved = torch.einsum("ndh,bnh->bnd", w_o.to(changed.device), clean - changed)
        dist = moved.norm(dim=-1)
        effects.append(dist if at_peak is None else dist * at_peak.to(dist.device))
    return torch.stack(effects, -1)


def _z_without(runner, layer: int, module, part, delta, encoded) -> torch.Tensor:
    """Return the layer's head outputs (float32) when one channel reads without ``delta``.

    The channel is one of ``q``, ``k`` or ``v``: ``module``, or its ``part`` of a fused
    projection.

    Args:
        runner: Model runner executing the modified forward pass.
        layer: Zero-based transformer layer index whose attention is patched.
        module: Separate or fused QKV projection module to patch.
        part: Slice or index selecting the channel in a fused projection, or ``None``.
        delta: Target unit's residual-stream write subtracted from the channel's read.
        encoded: Tokenized batch dictionary for the firing prompts.
    """
    read_point = _attn_read_point(runner, layer)
    norm = _norm(runner.layers[layer], PRE_ATTN_NORM_PATHS)
    state: dict = {}
    z: list[torch.Tensor] = []
    handles = [
        read_point.register_forward_pre_hook(
            _norm_without_delta(norm, delta, state), with_kwargs=True
        ),
        module.register_forward_hook(_swap_channel(module, part, state)),
        runner.attn_out(layer).register_forward_pre_hook(_capture_and_stop(z)),
    ]
    try:
        with torch.no_grad(), suppress(_StopForward):
            runner.forward(encoded)
    finally:
        for h in handles:
            h.remove()
    return z[-1].float()


def activation_wiring(
    runner: NeuronHookRunner,
    unit: Unit,
    prompts: Sequence[str],
    threshold: float,
    *,
    k: int = 10,
    batch_size: int = 8,
) -> Wiring | None:
    """Return the unit's top connections by attribution, at its peak on each firing prompt.

    A prompt fires when the unit reaches ``threshold``. ``None`` if it reaches it on none.
    See :class:`Wiring`.

    Args:
        runner: Model runner executing clean, gradient, and patched forward passes.
        unit: Auditable unit whose upstream and downstream connections are measured.
        prompts: Candidate prompts scanned for firing peaks.
        threshold: Minimum peak strength required for a prompt to count as firing.
        k: Maximum number of edges to keep in each direction and unit kind.
        batch_size: Number of prompts processed together in each forward batch.

    Returns:
        :class:`Wiring` with mean upstream and downstream activation-wiring edges across firing
        prompts, or ``None`` when no prompt reaches ``threshold``.

    Raises:
        ArchitectureNotSupportedError: When ``unit`` is an attention head on a model without
            supported attention wiring.
    """
    t = target_of(runner, unit)
    attention = _has_attention(runner)
    if t.site == "attn_in" and not attention:
        raise ArchitectureNotSupportedError("a head's wiring needs supported attention")
    up_n, up_h = _upstream_layers(t, parallel_residual(runner))
    down_n, down_h = _downstream_layers(runner, t)
    if not attention:
        up_h = down_h = range(0)
    w_out = {i: _mlp_outputs(runner, i) for i in up_n}  # [d, width]
    w_o = {i: _head_outputs(runner, i) for i in up_h}
    dtype = next(runner.model.parameters()).dtype
    acc = _Sums()
    for start in range(0, len(prompts), batch_size):
        encoded = runner.encode(list(prompts[start : start + batch_size]))
        cap = _clean_pass(runner, t, encoded, attention)
        found = _peak_gradient(runner, t, unit, encoded, cap, dtype, threshold)
        if found is None:
            continue
        grad, peaks, fired = found
        acc.used += int(fired.sum())
        with torch.no_grad():
            _add_upstream(acc, runner, cap, grad, fired, up_n, up_h, w_out, w_o)
            _add_downstream(acc, runner, t, encoded, cap, fired, peaks, down_n, down_h, dtype)
    if not acc.used:
        return None
    return Wiring(
        method="activations",
        upstream_neurons=_top("mlp_neuron", acc.mean("up_n", up_n), [""], k),
        upstream_heads=_top("attn_head", acc.mean("up_h", up_h), [""], k) if attention else None,
        downstream_neurons=_top("mlp_neuron", acc.mean("down_n", down_n), [""], k),
        downstream_heads=_top("attn_head", acc.mean("down_h", down_h), list(QKV), k)
        if attention
        else None,
        prompts=acc.used,
    )


class _Sums:
    """Per-(direction, layer) sums over the prompts where the unit fired, and their count."""

    def __init__(self) -> None:
        self.sums: dict[tuple[str, int], torch.Tensor] = {}
        self.used = 0

    def add(self, key, value) -> None:
        """Accumulate ``value`` into the running sum stored under ``key``.

        Args:
            key: ``(direction, layer)`` tuple identifying the sum bucket.
            value: Per-unit score tensor summed over the current firing batch.
        """
        self.sums[key] = self.sums[key] + value if key in self.sums else value

    def mean(self, kind: str, layers) -> list[tuple[int, torch.Tensor]]:
        """Return ``(layer, mean_scores)`` blocks divided by the number of firing prompts.

        Args:
            kind: Direction bucket prefix (``"up_n"``, ``"up_h"``, ``"down_n"``, or ``"down_h"``).
            layers: Iterable of layer indices to include in the output list.
        """
        blocks = []
        for i in layers:
            v = self.sums[(kind, i)] / self.used
            blocks.append((i, v if v.dim() == 2 else v[:, None]))
        return blocks


def _peak_gradient(runner, t: Target, unit: Unit, encoded, cap, dtype, threshold: float):
    """Return the read gradients, the peaks, and the mask of prompts that fired.

    Each gradient is of a firing prompt's peak strength with respect to the unit's read.
    ``None`` if no prompt fired.

    Args:
        runner: Model runner used when evaluating head strength with gradients.
        t: Wiring target providing the strength function or head parameters.
        unit: Auditable unit specifying whether the first token is skipped.
        encoded: Tokenized batch dictionary providing ``attention_mask`` and ``input_ids``.
        cap: Clean-pass capture mapping containing the unit's ``"read"`` tensor.
        dtype: Model parameter dtype used for the differentiable read tensor.
        threshold: Minimum peak strength required for a prompt to count as firing.
    """
    mask = encoded.get("attention_mask", torch.ones_like(encoded["input_ids"])).bool()
    x = cap["read"].to(dtype).requires_grad_(True)
    with torch.enable_grad():
        s = t.strength(x) if t.strength is not None else _head_strength(runner, t, encoded, x)
        measured = mask & (mask.cumsum(-1) > int(unit.skip_first))  # protocol 0.8
        on_device = measured.to(s.device)  # pragma: no mutate, equivalent: one device on CPU
        s = s.float().masked_fill(~on_device, -1.0)
        peak_values, peaks = s.max(-1)
        fired = peak_values.detach() >= threshold
        if not fired.any():
            return None
        (grad,) = torch.autograd.grad(peak_values[fired].sum(), x)
    return grad.float()[fired], peaks[fired], fired


def _add_upstream(acc: _Sums, runner, cap, grad, fired, up_n, up_h, w_out, w_o) -> None:
    """Accumulate upstream neuron and head attribution scores for firing prompts.

    Args:
        acc: Running sum accumulator updated in place.
        runner: Model runner providing ``n_heads`` for reshaping head outputs.
        cap: Clean-pass capture mapping holding upstream ``"acts"`` and ``"z"``.
        grad: Gradient of peak strength with respect to the target's read for firing prompts.
        fired: Boolean batch mask selecting prompts that reached the firing threshold.
        up_n: Upstream layer indices for MLP neurons.
        up_h: Upstream layer indices for attention heads.
        w_out: Mapping of upstream layer index to down-projection weight ``[d, width]``.
        w_o: Mapping of upstream layer index to per-head output weights ``[n_heads, d, hd]``.
    """
    for i in up_n:
        per_neuron = (grad @ w_out[i].to(grad.device)) * cap["acts"][i][fired]
        if i in cap["mlp_scale"]:
            per_neuron = per_neuron * cap["mlp_scale"][i][fired].to(grad.device)
        acc.add(("up_n", i), per_neuron.sum((0, 1)))
    for i in up_h:
        z = cap["z"][i][fired].reshape(*grad.shape[:2], runner.n_heads, -1)
        if i in cap["attn_scale"]:
            z = z * cap["attn_scale"][i][fired].unsqueeze(-1).to(z.device)
        per_head = torch.einsum("bsd,ndh,bsnh->n", grad, w_o[i].to(grad.device), z)
        acc.add(("up_h", i), per_head)


def _add_downstream(acc: _Sums, runner, t, encoded, cap, fired, peaks, down_n, down_h, dtype):
    """Accumulate downstream neuron and head effects when removing ``t``'s write at peaks.

    Args:
        acc: Running sum accumulator updated in place.
        runner: Model runner executing downstream MLP and attention evaluations.
        t: Wiring target computing the unit's residual-stream write from ``cap``.
        encoded: Tokenized batch dictionary for the current prompt batch.
        cap: Clean-pass capture mapping holding downstream ``"mlp_in"`` and ``"z"``.
        fired: Boolean batch mask selecting prompts that reached the firing threshold.
        peaks: Peak token position for each firing prompt.
        down_n: Downstream layer indices for MLP neurons.
        down_h: Downstream layer indices for attention heads.
        dtype: Model parameter dtype used for downstream MLP evaluations.
    """
    delta = t.written(cap)
    rows = torch.arange(len(peaks))
    at_peak = delta[fired][rows, peaks]
    for i in down_n:
        resid = cap["mlp_in"][i][fired][rows, peaks]
        both = torch.cat([resid, resid - at_peak]).to(dtype)
        after = _mlp_activations(runner, i, both).float()
        acc.add(("down_n", i), (after[: len(peaks)] - after[len(peaks) :]).sum(0))
    if down_h:  # empty without supported attention
        sub = {key: v[fired] for key, v in encoded.items()}
        kept = {
            **cap,
            "z": {i: v[fired] for i, v in cap["z"].items()},
            "attn_scale": {i: v[fired] for i, v in cap["attn_scale"].items()},
        }
        for i in down_h:
            effects = _downstream_head_effects(runner, sub, kept, delta[fired], i, peaks)
            acc.add(("down_h", i), effects.sum(0))
