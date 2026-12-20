"""Apply a patch chain to a model in memory, and remove it again (issue #5229).

Every operation is a forward hook, so the model's own weights are never written, and
removing the hooks restores the base model exactly. A weight edit ΔW on a layer adds
``x @ ΔWᵀ`` to that layer's output, which is what editing the weight would do.

``strength`` scales every operation's effect: 1 applies the patch, and 0 must give the base
model (:func:`zero_start_check`). A non-additive op mixes, ``x + strength·(edited − x)``.
A gated op is further multiplied by its gate's output at each position.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn

from openinterpretability.patches import tensors
from openinterpretability.patches.gates import Gates, inputs_of
from openinterpretability.patches.graph import (
    Graph,
    PassStack,
    hook_point,
    parameter_hook,
    parse,
)
from openinterpretability.patches.readers import add_head, compiled, memory, on
from openinterpretability.patches.schema import OP_TYPES, Op, PatchError

FLOAT32_NOISE = 1e-4  # largest |Δ logit| that the zero-start check calls equal (#4749)
ACTS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "gelu": nn.functional.gelu, "relu": torch.relu, "silu": nn.functional.silu,
}  # fmt: skip


class ZeroStartError(AssertionError):
    """A patch at zero strength changed the base model's logits."""


def _like(value, like: torch.Tensor) -> torch.Tensor:
    """``value`` as a float32 tensor on the device of ``like``.

    Args:
        value: a number, a list of numbers or a tensor.
        like: the tensor whose device to use.
    """
    where = {"device": like.device, "dtype": torch.float32}  # pragma: no mutate, equivalent: CPU
    return torch.as_tensor(value, **where)  # pragma: no mutate, equivalent: float32 values


class _Context:
    """What the hooks of one applied chain share.

    Args:
        model: Loaded Hugging Face model that receives the forward hooks.
        gates: Mapping from full gate ref to its parameter dict.
        strength: Global multiplier scaling every operation's effect.
        root: Optional tensor store directory for loading blob references.
    """

    def __init__(self, model: nn.Module, gates: dict[str, dict], strength: float, root):
        self.graph = Graph(model)
        self.strength, self.root = strength, root
        self.gates = Gates(gates, self.load)
        self.handles: list = []
        self.blobs: dict[str, torch.Tensor] = {}

    def load(self, value) -> torch.Tensor:
        """Load a tensor parameter from ``root`` or convert an inline value.

        Each blob is read and checked one time for each applied chain. A hook that runs on
        each forward pass then uses the tensor in memory (#13180).

        Args:
            value: Tensor ref dict, nested list of numbers, or scalar number.
        """
        if not tensors.is_tensor_ref(value):
            return tensors.load(value, self.root)
        sha = value[tensors.KEY]
        if sha not in self.blobs:
            self.blobs[sha] = tensors.load(value, self.root)
        return self.blobs[sha]

    def factor(self, op: Op, ref: str, like: torch.Tensor) -> torch.Tensor:
        """``strength`` times the op's own ``scale``, times its gate, shaped to ``like``.

        Args:
            op: Operation whose scale and optional gate set the factor.
            ref: Full ``<patch-id>:<op-id>`` ref used to resolve a local gate name.
            like: Reference tensor whose device and rank shape the factor.
        """
        f = self.strength * float(op.params.get("scale", 1.0))
        if op.gate is None:
            return _like(f, like)
        g = on(self.gates.output(_resolve(op.gate, ref)), like)
        return f * g.reshape((*g.shape, *([1] * (like.dim() - 2))))  # a forced gate is a scalar

    def at(self, point: str, fn) -> None:
        """Register ``fn`` at hook point ``point`` and record its handle.

        Args:
            point: Canonical hook point name on ``self.graph``.
            fn: Hook callback to register.
        """
        self.handles.append(hook_point(self.graph, point, fn))


def _resolve(name: str, ref: str) -> str:
    """A gate name as a full ref: a bare op_id belongs to the same patch as ``ref``.

    Args:
        name: Bare op id or already qualified ``<patch-id>:<op-id>`` ref.
        ref: Full ref of the operation referencing the gate.
    """
    return name if ":" in name else f"{ref.split(':')[0]}:{name}"


def _shaped(tensor: torch.Tensor, shape: tuple[int, ...], op: Op, what: str) -> torch.Tensor:
    """``tensor``, if it has ``shape``. PyTorch would broadcast some wrong shapes (#15110).

    Args:
        tensor: A tensor that a weight operation holds.
        shape: The shape that the edited parameter needs.
        op: The operation, named in the error.
        what: What the tensor is, for the error.

    Raises:
        PatchError: When the shape differs.
    """
    if tuple(tensor.shape) != shape:
        raise PatchError(
            f"{op.type} op {op.op_id!r} on {op.targets[0]}: {what} has shape "
            f"{tuple(tensor.shape)}, and the parameter needs {shape}"
        )
    return tensor


def _delta(ctx: _Context, op: Op, target: str) -> torch.Tensor:
    """The change ΔW (or Δb) that a weight edit makes to parameter ``target``.

    Hooks and :func:`~.export.bake` both read it, so both refuse the same bad edits.

    Args:
        ctx: Shared context holding the model graph and tensor loader.
        op: Weight operation specifying the delta form and parameters.
        target: Canonical parameter name being edited.

    Raises:
        PatchError: When a tensor has the wrong shape, or a value of ΔW is not finite.
    """
    delta = _raw_delta(ctx, op, target)
    if not torch.isfinite(delta).all():
        raise PatchError(
            f"{op.type} op {op.op_id!r} on {target}: the change holds values that are not finite"
        )
    return delta


def _raw_delta(ctx: _Context, op: Op, target: str) -> torch.Tensor:
    """ΔW (or Δb) with its shape checked and its values not checked.

    Args:
        ctx: Shared context holding the model graph and tensor loader.
        op: Weight operation specifying the delta form and parameters.
        target: Canonical parameter name being edited.
    """
    p, kind, shape = op.params, op.type, ctx.graph.shape(target)
    if kind == "dense_add":
        return _shaped(ctx.load(p["delta"]), shape, op, "delta")
    if kind == "lowrank_add":
        a, b = ctx.load(p["A"]), ctx.load(p["B"])
        rank = b.shape[-1]
        return _shaped(b, (shape[0], rank), op, "B") @ _shaped(a, (rank, *shape[1:]), op, "A")
    current = ctx.graph.weight(target)
    if kind == "sparse_add":
        delta = torch.zeros_like(current)
        index = [int(i) for i in p["index"]]
        values = ctx.load(p["values"])
        if p["axis"] == "row" or current.dim() == 1:
            delta[index] = _shaped(values, (len(index), *shape[1:]), op, "values")
        else:
            delta[:, index] = _shaped(values, (shape[0], len(index)), op, "values")
        return delta
    if kind == "replace":
        return _shaped(ctx.load(p["value"]), shape, op, "value") - current
    return (float(p["factor"]) - 1.0) * current  # scale


@torch.no_grad()
def weight_sizes(model: nn.Module, ops: Sequence[tuple[str, Op]],
                 root: Path | None = None) -> list[tuple[str, str, int, float]]:  # fmt: skip
    """The size of each weight op's edit, as its rank and its norm relative to the parameter.

    These are information for a reader, not a limit (#15110). A gate and the patch's strength
    are not counted.

    Args:
        model: Loaded Hugging Face model that the patch edits.
        ops: Replayed ``(ref, op)`` sequence. Ops that are not weight edits are left out.
        root: Optional tensor store directory for loading blob references.

    Returns:
        One ``(ref, target, rank, norm)`` for each weight op. ``norm`` is the Frobenius norm
        ‖scale·ΔW‖ / ‖W‖, and it is infinite when the parameter is all zeros or is a bias
        that the model does not have. The rank of a bias edit is 1, or 0 when it changes nothing.

    Raises:
        PatchError: When an edit has the wrong shape or a value that is not finite.

    Examples:
        >>> from transformers import GPT2Config, GPT2LMHeadModel
        >>> model = GPT2LMHeadModel(GPT2Config(n_layer=1, n_embd=8, n_head=2, vocab_size=16))
        >>> op = Op(op_id="s", type="scale", targets=["blocks.0.mlp.W_in"],
        ...         params={"factor": 1.5})
        >>> [(ref, target, rank, round(norm, 3))
        ...  for ref, target, rank, norm in weight_sizes(model, [("p:s", op)])]
        [('p:s', 'blocks.0.mlp.W_in', 8, 0.5)]
    """
    ctx = _Context(model, {}, 1.0, root)
    sizes = []
    for ref, op in ops:
        if OP_TYPES[op.type].family != "weight":
            continue
        (target,) = op.targets
        edit = float(op.params.get("scale", 1.0)) * _delta(ctx, op, target)
        rank = int(torch.linalg.matrix_rank(edit if edit.dim() == 2 else edit[None]))
        current = getattr(*ctx.graph.parameter(target))
        whole = 0.0 if current is None else float(current.float().norm())
        sizes.append((ref, target, rank, float(edit.norm()) / whole if whole else math.inf))
    return sizes


def _weight(ctx: _Context, ref: str, op: Op) -> None:
    """Install a parameter hook that adds the scaled weight or bias delta.

    Args:
        ctx: Shared hook context for the active patch chain.
        ref: Full ``<patch-id>:<op-id>`` ref of ``op``.
        op: Weight-family operation to install.
    """
    (target,) = op.targets
    delta = _delta(ctx, op, target)
    bias = ctx.graph.parameter(target)[1] == "bias"

    def add(x: torch.Tensor) -> torch.Tensor:
        """Compute the scaled output delta for layer input ``x``.

        Args:
            x: Float32 input tensor entering the edited layer.
        """
        term = on(delta, x).expand(*x.shape[:-1], -1) if bias else x @ on(delta, x).t()
        return ctx.factor(op, ref, term) * term

    ctx.handles.extend(parameter_hook(ctx.graph, target, add))


def _act(ctx: _Context, op: Op, layer: int) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return the activation function named by ``op`` or the layer's MLP activation.

    Args:
        ctx: Shared hook context holding the model graph.
        op: Operation with an optional ``act`` parameter.
        layer: Block index whose MLP provides the default activation.
    """
    name = op.params.get("act")
    if name:
        return ACTS[name]
    mlp = ctx.graph.block(layer, "mlp")
    return getattr(mlp, "act", None) or mlp.act_fn


def _add_neurons(ctx: _Context, ref: str, op: Op) -> None:
    """New MLP neurons, read from the MLP's input and added to its output.

    Args:
        ctx: Shared hook context for the active patch chain.
        ref: Full ``<patch-id>:<op-id>`` ref of ``op``.
        op: ``add_neurons`` operation carrying neuron weights and optional gate.
    """
    (target,) = op.targets  # blocks.<i>.mlp.hook_out
    layer = parse(target).layer
    p = op.params
    w_in, w_out = ctx.load(p["W_in"]), ctx.load(p["W_out"])
    b_in = ctx.load(p["b_in"]) if "b_in" in p else torch.zeros(w_in.shape[0])
    w_gate = ctx.load(p["W_gate"]) if "W_gate" in p else None
    act, seen = _act(ctx, op, layer), PassStack()  # per thread (#10165)
    ctx.at(f"blocks.{layer}.mlp.hook_in", seen.push)

    def add(out: torch.Tensor) -> torch.Tensor:
        """Add the new neurons' output to the base MLP output ``out``.

        Args:
            out: Base MLP output tensor at ``target``.
        """
        x = seen.pop().float()
        pre = x @ on(w_in, x).t() + on(b_in, x)
        h = act(x @ on(w_gate, x).t()) * pre if w_gate is not None else act(pre)
        term = h @ on(w_out, x).t()
        return out + (ctx.factor(op, ref, term) * term).to(out.dtype)

    ctx.at(target, add)


def _module(ctx: _Context, spec: dict, x: torch.Tensor) -> torch.Tensor:
    """Run a small block from the module registry (schema.MODULES) on ``x``.

    Args:
        ctx: Shared hook context used to load the module's tensors.
        spec: Module spec dict with ``kind``, weights, and optional ``ln`` or ``act``.
        x: Float32 input tensor entering the inserted module.
    """
    if spec.get("ln"):
        x = nn.functional.layer_norm(x, x.shape[-1:])

    def affine(x: torch.Tensor, w: str, b: str) -> torch.Tensor:
        """Apply one affine layer whose weight and bias keys are ``w`` and ``b``.

        Args:
            x: Input tensor for the linear transform.
            w: Key in ``spec`` holding the weight matrix.
            b: Optional key in ``spec`` holding the bias vector.
        """
        return x @ on(ctx.load(spec[w]), x).t() + on(ctx.load(spec.get(b, 0.0)), x)

    if spec["kind"] == "linear":
        return affine(x, "W", "b")
    if spec["kind"] != "mlp":
        raise PatchError(f"unknown module kind {spec['kind']!r}")
    return affine(ACTS[spec.get("act", "gelu")](affine(x, "W1", "b1")), "W2", "b2")


def _residual(ctx: _Context, ref: str, op: Op, spec: dict) -> None:
    """A residual-additive block: it reads ``input`` and adds its output at the target.

    Args:
        ctx: Shared hook context for the active patch chain.
        ref: Full ``<patch-id>:<op-id>`` ref of ``op``.
        op: Structural operation defining target, input hook, and gate.
        spec: Module spec dict passed to :func:`_module`.
    """
    (target,) = op.targets
    source = op.params.get("input", target)
    seen = PassStack()  # per thread (#10165)
    if source != target:
        ctx.at(source, seen.push)

    def add(out: torch.Tensor) -> torch.Tensor:
        """Add the scaled module output to ``out`` at ``target``.

        Args:
            out: Base tensor at the target hook point.
        """
        x = (seen.pop() if seen else out).float()
        term = _module(ctx, spec, x)
        return out + (ctx.factor(op, ref, term) * term).to(out.dtype)

    ctx.at(target, add)


def _structural(ctx: _Context, ref: str, op: Op) -> None:
    """Install one structural-family operation onto ``ctx``.

    Args:
        ctx: Shared hook context for the active patch chain.
        ref: Full ``<patch-id>:<op-id>`` ref of ``op``.
        op: Structural operation (``add_neurons``, ``add_layer``, ``add_module``, ``add_head``
            or ``prune``).
    """
    if op.type == "add_neurons":
        return _add_neurons(ctx, ref, op)
    if op.type == "add_layer":  # a residual MLP block after the target block
        spec = {"kind": "mlp", "ln": True, **op.params}  # _module reads only its own keys
        return _residual(ctx, ref, op, spec)
    if op.type == "add_module":
        return _residual(ctx, ref, op, op.params["module"])
    if op.type == "add_head":
        return add_head(ctx, ref, op)
    return _prune(ctx, ref, op)


def _set_unit(ctx: _Context, ref: str, op: Op, point: str, index: slice | int, value) -> None:
    """Move the unit at ``index`` of ``point`` towards ``value``, by the op's factor.

    Args:
        ctx: Shared hook context for the active patch chain.
        ref: Full ``<patch-id>:<op-id>`` ref of ``op``.
        op: Operation providing scale and optional gate.
        point: Canonical hook point whose last dimension holds the unit.
        index: Integer index or slice selecting the target unit or head span.
        value: Target scalar or tensor value to interpolate toward.
    """

    def move(x: torch.Tensor) -> torch.Tensor:
        """Blend the indexed slice of ``x`` toward ``value``.

        Args:
            x: Activation tensor at ``point``.
        """
        x = x.clone()
        old = x[..., index].float()
        f = ctx.factor(op, ref, old)  # a gate shaped [batch, seq], or [batch, seq, 1] for a span
        x[..., index] = old + f * (_like(value, x) - old)  # the assignment casts to x's dtype
        return x

    ctx.at(point, move)


def _prune(ctx: _Context, ref: str, op: Op) -> None:
    """Zero or mean ablation of one neuron or one head (``value`` holds the mean).

    Args:
        ctx: Shared hook context for the active patch chain.
        ref: Full ``<patch-id>:<op-id>`` ref of ``op``.
        op: ``prune`` operation naming the layer, unit kind, index, and mode.
    """
    (target,) = op.targets
    layer, p = parse(target).layer, op.params
    value = float(p.get("value", 0.0)) if p.get("mode") == "mean" else 0.0
    if p["unit"] == "neuron":
        return _set_unit(ctx, ref, op, f"blocks.{layer}.mlp.hook_post", int(p["index"]), value)
    width = ctx.graph.weight(f"blocks.{layer}.attn.W_O").shape[1] // ctx.graph.heads  # [out, in]
    head = int(p["index"])
    span = slice(head * width, (head + 1) * width)
    return _set_unit(ctx, ref, op, f"blocks.{layer}.attn.hook_z", span, value)


def _activation(ctx: _Context, ref: str, op: Op) -> None:
    """Install one activation-family operation (``clamp`` or ``steer``).

    Args:
        ctx: Shared hook context for the active patch chain.
        ref: Full ``<patch-id>:<op-id>`` ref of ``op``.
        op: Activation operation naming its hook target and parameters.
    """
    (target,) = op.targets
    if op.type == "clamp":
        return _set_unit(ctx, ref, op, target, int(op.params["index"]), op.params["value"])
    vector = ctx.load(op.params["vector"])  # steer

    def add(x: torch.Tensor) -> torch.Tensor:
        """Add the scaled steering vector to activation tensor ``x``.

        Args:
            x: Activation tensor at ``target``.
        """
        term = on(vector, x).expand(*x.shape[:-1], -1)
        return x + (ctx.factor(op, ref, term) * term).to(x.dtype)

    return ctx.at(target, add)


INSTALL = {"weight": _weight, "structural": _structural, "activation": _activation,
           "memory": memory, "compiled": compiled}  # fmt: skip


def _recorders(ctx: _Context, gates: dict[str, dict]) -> None:
    """Record every hook point that a gate reads, once per forward pass.

    Args:
        ctx: Shared hook context holding the gate evaluator and handles.
        gates: Mapping from full gate ref to its parameter dict.
    """
    points = sorted({p for params in gates.values() for p in inputs_of(params["function"])})
    for point in points:
        ctx.at(point, lambda x, point=point: ctx.gates.values.__setitem__(point, x))
    ctx.handles.append(ctx.graph.model.register_forward_pre_hook(lambda *_: ctx.gates.reset()))


@contextmanager
def applied(model: nn.Module, ops: Sequence[tuple[str, Op]], strength: float = 1.0,
            root: Path | None = None, observe: list | None = None):  # fmt: skip
    """Apply ``ops`` (from :func:`~.history.replay`) to ``model`` for the ``with`` block.

    With ``observe``, each forward pass appends the outputs of the gates it used, by ref.

    Args:
        model: Loaded Hugging Face model patched through forward hooks.
        ops: Replayed ``(ref, op)`` sequence in application order.
        strength: Global multiplier scaling every operation's effect.
        root: Optional tensor store directory for loading blob references.
        observe: Optional list that receives per-pass gate output dicts by ref.

    Yields:
        The ``model`` instance with all patch hooks installed for the block.

    Raises:
        PatchError: When any op in ``ops`` uses a registry type that is not built yet.
    """
    gates = {ref: op.params for ref, op in ops if op.type == "gate"}
    for op in (op for _, op in ops if not OP_TYPES[op.type].built):
        raise PatchError(f"operation type {op.type!r} is in the registry but not built yet")
    ctx = _Context(model, gates, strength, root)
    # SDPA does not return attention weights, so attention_score gates need eager mode.
    eager = any(p["function"]["kind"] == "attention_score" for p in gates.values())
    old = model.config._attn_implementation
    try:
        if eager:
            model.set_attn_implementation("eager")
        _recorders(ctx, gates)
        if observe is not None:

            def record(*_) -> None:
                """Append this forward pass's cached gate outputs to ``observe``.

                Args:
                    *_: Module, inputs, and outputs passed by PyTorch.
                """
                observe.append({ref: v.detach().cpu() for ref, v in ctx.gates.cache.items()})

            ctx.handles.append(model.register_forward_hook(record))
        for ref, op in ops:
            family = OP_TYPES[op.type].family
            if family in INSTALL:
                INSTALL[family](ctx, ref, op)
        yield model
    finally:
        for handle in ctx.handles:
            handle.remove()
        if eager:
            model.set_attn_implementation(old)


@torch.no_grad()
def logits(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """The model's logits on ``input_ids``, as float32.

    Args:
        model: Hugging Face causal language model to run.
        input_ids: Integer token id tensor of shape ``[batch, seq]``.

    Returns:
        Float32 logit tensor from ``model(input_ids=input_ids).logits``.

    Examples:
        >>> from types import SimpleNamespace
        >>> m = lambda input_ids: SimpleNamespace(logits=input_ids)
        >>> logits(m, torch.tensor([[1, 2]])).tolist()
        [[1.0, 2.0]]
    """
    return model(input_ids=input_ids).logits.float()


@torch.no_grad()
def zero_start_check(model: nn.Module, ops: Sequence[tuple[str, Op]], input_ids: torch.Tensor,
                     strength: float = 0.0, root: Path | None = None) -> float:  # fmt: skip
    """Raise :class:`ZeroStartError` unless the patch at ``strength`` keeps the base logits.

    The default, 0, checks the patch with every output scale at zero. Strength 1 checks ops
    that are the identity as they start (``identity_at_init``). Return the largest |Δ logit|.

    Args:
        model: Loaded Hugging Face model to compare before and after patching.
        ops: Replayed ``(ref, op)`` sequence to apply at ``strength``.
        input_ids: Integer token id tensor used to measure logit drift.
        strength: Patch strength to test (0.0 for zero-start, 1.0 for identity-at-init).
        root: Optional tensor store directory for loading blob references.

    Returns:
        Largest absolute logit difference between the patched and base models.

    Raises:
        ZeroStartError: When the maximum logit difference exceeds :data:`FLOAT32_NOISE` or is
            not finite.
        PatchError: When a weight op has the wrong shape or a value that is not finite.
    """
    base = logits(model, input_ids)
    with applied(model, ops, strength, root):
        patched = logits(model, input_ids)
    gap = float((patched - base).abs().max())
    if not gap <= FLOAT32_NOISE:  # a NaN gap fails too: every comparison with NaN is false
        raise ZeroStartError(f"patch at strength {strength} moves a logit by {gap:.3g}")
    return gap
