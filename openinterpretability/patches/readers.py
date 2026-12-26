"""Ops that read hook points and add a term at their target.

``add_head`` and ``table`` came with #13278, ``compiled`` with #13748, and ``datastore`` and
``reft`` with #5298.

:mod:`openinterpretability.patches.apply` installs them. Each one reads the residual
states at its ``input`` hook point, or, for ``compiled``, at each point in its ``inputs``
list. By default, that point is its target. Each one adds its term at the target, times the
op's factor.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from torch import nn

from openinterpretability.patches.graph import PassStack
from openinterpretability.patches.schema import Op, PatchError

if TYPE_CHECKING:
    from openinterpretability.patches.apply import _Context

HEAD_KEYS = ("W_Q", "W_K", "W_V", "W_O")


def on(tensor: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """``tensor`` on the device of ``like``.

    Args:
        tensor: the tensor to move.
        like: the tensor whose device to use.

    Returns:
        ``tensor``, moved if its device differs.

    Examples:
        >>> on(torch.ones(2), torch.zeros(1)).device.type
        'cpu'
    """
    return tensor.to(like.device)  # pragma: no mutate, equivalent: one device on CPU


def head_term(x: torch.Tensor, w: dict[str, torch.Tensor]) -> torch.Tensor:
    """One causal attention head on ``x`` (``[batch, positions, d]``), after a layer norm.

    The layer norm has no affine terms. The output is ``W_O`` times the attention-weighted
    values, ``[batch, positions, d_model]``. A position attends to itself and to the
    positions before it, so right padding never reaches a real position.

    Args:
        x: The residual states that the head reads.
        w: ``W_Q``, ``W_K`` and ``W_V`` (``[d_head, d]``) and ``W_O`` (``[d_model, d_head]``).

    Returns:
        The head's output.

    Examples:
        >>> x = torch.randn(1, 3, 4)
        >>> w = {k: torch.zeros(2, 4) for k in ("W_Q", "W_K", "W_V")} | {"W_O": torch.zeros(4, 2)}
        >>> head_term(x, w).abs().sum().item()
        0.0
    """
    x = nn.functional.layer_norm(x, x.shape[-1:])
    q, k, v = (x @ w[name].t() for name in ("W_Q", "W_K", "W_V"))
    scores = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
    n = x.shape[-2]
    future = torch.ones(n, n, dtype=torch.bool, device=x.device).triu(1)
    pattern = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
    return (pattern @ v) @ w["W_O"].t()


def _install(ctx: _Context, ref: str, op: Op, term: Callable[[torch.Tensor], torch.Tensor]) -> None:
    """Add ``term(x)`` at the op's target, where ``x`` is the state at its ``input`` point.

    Args:
        ctx: Shared hook context for the active patch chain.
        ref: Full ``<patch-id>:<op-id>`` ref of ``op``.
        op: The operation, with one target.
        term: Gives the term to add from the float32 input states.
    """
    (target,) = op.targets
    source = op.params.get("input", target)
    seen = PassStack()  # per thread (#10165)
    if source != target:
        ctx.at(source, seen.push)

    def add(out: torch.Tensor) -> torch.Tensor:
        """Add the op's scaled term to ``out``.

        Args:
            out: Base tensor at ``target``.
        """
        value = term((seen.pop() if seen else out).float())
        return out + (ctx.factor(op, ref, value) * value).to(out.dtype)

    ctx.at(target, add)


def add_head(ctx: _Context, ref: str, op: Op) -> None:
    """An added attention head: it reads ``input`` and adds its output at the target.

    Args:
        ctx: Shared hook context for the active patch chain.
        ref: Full ``<patch-id>:<op-id>`` ref of ``op``.
        op: The ``add_head`` operation.
    """
    w = {k: ctx.load(op.params[k]) for k in HEAD_KEYS}
    _install(ctx, ref, op, lambda x: head_term(x, {k: on(v, x) for k, v in w.items()}))


def memory(ctx: _Context, ref: str, op: Op) -> None:
    """Install a memory op: a ``datastore`` (:func:`datastore`), or a ``table``.

    A ``table`` is a key → value memory beside the model (GRACE's codebook). Its ``params``:
    ``keys`` ``[n, d]``, ``values`` ``[n, d_model]``, ``radius`` (a cosine) and ``input``
    (the hook point that the keys match, by default the target). At each position the
    nearest key by cosine is found. When its cosine is above ``radius``, that key's value is
    added at the target, times the op's factor.

    Args:
        ctx: Shared hook context for the active patch chain.
        ref: Full ``<patch-id>:<op-id>`` ref of ``op``.
        op: The ``table`` or ``datastore`` operation.
    """
    if op.type == "datastore":
        datastore(ctx, ref, op)
        return
    p = op.params
    keys = nn.functional.normalize(ctx.load(p["keys"]), dim=-1)
    values, radius = ctx.load(p["values"]), float(p["radius"])

    def term(x: torch.Tensor) -> torch.Tensor:
        """The value of the nearest key, where it is near enough, else zero.

        Args:
            x: The input states.
        """
        best, index = (nn.functional.normalize(x, dim=-1) @ on(keys, x).t()).max(dim=-1)
        return on(values, x)[index] * (best > radius).unsqueeze(-1).float()

    _install(ctx, ref, op, term)


def neighbour_logprobs(x: torch.Tensor, keys: torch.Tensor, tokens: torch.Tensor, k: int,
                       temperature: float, vocabulary: int) -> torch.Tensor:  # fmt: skip
    """The log-probabilities of the next token from the ``k`` keys nearest to each state.

    Each key votes for its stored token. Its vote is a softmax, over the ``k`` keys, of the
    negative squared L2 distance divided by ``temperature`` (kNN-LM,
    ``docs/literature/knn-lm.md``).

    Args:
        x: The states, ``[batch, positions, d]``.
        keys: The stored states, ``[n, d]``.
        tokens: The stored next token of each key, ``[n]``.
        k: How many keys vote. All vote when there are fewer.
        temperature: The softmax temperature.
        vocabulary: The number of tokens.

    Returns:
        Log-probabilities, ``[batch, positions, vocabulary]``: ``-inf`` for a token with no vote.

    Examples:
        >>> keys, tokens = torch.tensor([[0.0], [1.0], [9.0]]), torch.tensor([2, 2, 0])
        >>> neighbour_logprobs(torch.zeros(1, 1, 1), keys, tokens, 2, 1.0, 3).exp().tolist()
        [[[0.0, 0.0, 1.0]]]
    """
    distances = torch.cdist(x.flatten(0, 1), keys).square()
    near, index = distances.topk(min(k, len(keys)), largest=False)
    votes = (-near / temperature).softmax(dim=-1)
    p = votes.new_zeros(len(votes), vocabulary).scatter_add_(1, tokens[index], votes)
    return p.log().unflatten(0, x.shape[:2])


def datastore(ctx: _Context, ref: str, op: Op) -> None:
    """Install a ``datastore`` op: kNN-LM's retrieval, mixed into the output (#5298).

    ``params``: ``keys`` ``[n, d]``, ``values`` (the next token of each key), ``k``,
    ``temperature`` and ``input`` (the hook point that the keys match). The target is
    ``hook_logits``. The next token's probability becomes ``(1 - f)·p_model + f·p_neighbours``,
    where ``f`` is the op's factor, held in [0, 1]. So kNN-LM's λ is the op's ``scale``. The
    new logits differ from the model's by the change of the log-probability, so ``f`` = 0
    keeps them.

    Args:
        ctx: Shared hook context for the active patch chain.
        ref: Full ``<patch-id>:<op-id>`` ref of ``op``.
        op: The ``datastore`` operation.

    Raises:
        PatchError: The target is not ``hook_logits``.

    Examples:
        >>> import torch
        >>> from transformers import GPT2Config, GPT2LMHeadModel
        >>> from openinterpretability.patches.apply import applied, logits
        >>> config = GPT2Config(n_layer=1, n_embd=4, n_head=1, vocab_size=8)
        >>> model, ids = GPT2LMHeadModel(config).eval(), torch.tensor([[1, 2, 3]])
        >>> op = Op(op_id="d", type="datastore", targets=["hook_logits"],
        ...         params={"keys": [[0.0] * 4], "values": [5], "k": 1, "temperature": 1.0,
        ...                 "input": "blocks.0.hook_resid_post"})
        >>> with applied(model, [("p:d", op)]):
        ...     logits(model, ids).argmax(-1).tolist()
        [[5, 5, 5]]
    """
    if op.targets != ["hook_logits"]:
        raise PatchError(f"datastore op {op.op_id!r} targets hook_logits, not {op.targets}")
    p = op.params
    keys, tokens = ctx.load(p["keys"]), ctx.load(p["values"]).long()
    k, temperature = int(p["k"]), float(p["temperature"])
    seen = PassStack()  # per thread (#10165)
    ctx.at(p["input"], seen.push)

    def mix(out: torch.Tensor) -> torch.Tensor:
        """Mix the neighbours' distribution into the logits ``out``.

        Args:
            out: The model's logits.
        """
        x = seen.pop().float()
        near = neighbour_logprobs(x, on(keys, x), on(tokens, x), k, temperature, out.shape[-1])
        own = out.float().log_softmax(dim=-1)
        f = ctx.factor(op, ref, own).clamp(0.0, 1.0)
        mixed = torch.logaddexp(torch.log1p(-f) + own, f.log() + near)
        return out + (mixed - own).to(out.dtype)

    ctx.at("hook_logits", mix)


def reft(ctx: _Context, ref: str, op: Op) -> None:
    """Install a ``reft`` op: LoReFT, an edit of the state in a low-rank subspace (#5298).

    ``params``: ``R`` and ``W`` (``[r, d]``) and ``b`` (``[r]``). At the target, the state
    ``h`` becomes ``h + Rᵀ(W·h + b - R·h)``, times the op's factor. In LoReFT, the rows of
    ``R`` are orthonormal. Then the edit sets the state's part in their span to ``W·h + b``.
    With ``W = R`` and ``b = 0``, it is the identity.

    Args:
        ctx: Shared hook context for the active patch chain.
        ref: Full ``<patch-id>:<op-id>`` ref of ``op``.
        op: The ``reft`` operation.

    Examples:
        >>> import torch
        >>> from transformers import GPT2Config, GPT2LMHeadModel
        >>> from openinterpretability.patches.apply import applied, logits
        >>> config = GPT2Config(n_layer=1, n_embd=4, n_head=1, vocab_size=8)
        >>> model, ids = GPT2LMHeadModel(config).eval(), torch.tensor([[1, 2, 3]])
        >>> row = [[1.0, 0.0, 0.0, 0.0]]
        >>> op = Op(op_id="t", type="reft", targets=["blocks.0.hook_resid_post"],
        ...         params={"R": row, "W": row, "b": [0.0]})
        >>> with applied(model, [("p:t", op)]):  # W = R and b = 0: the identity
        ...     same = logits(model, ids)
        >>> torch.equal(same, logits(model, ids))
        True
    """
    r, w, b = (ctx.load(op.params[name]) for name in ("R", "W", "b"))

    def term(h: torch.Tensor) -> torch.Tensor:
        """The change of the state ``h``.

        Args:
            h: The states at the target.
        """
        return (h @ on(w - r, h).t() + on(b, h)) @ on(r, h)

    _install(ctx, ref, op, term)


def compiled_term(states: list[torch.Tensor], read: list[dict[str, torch.Tensor]],
                  table: torch.Tensor, write: torch.Tensor) -> torch.Tensor:  # fmt: skip
    """The output of a compiled module: read adapter, core table and write adapter (#13748).

    The read adapter has one linear probe for each operand. A probe reads the input states,
    joined along their last dimension, and gives a softmax over the operand's values. The
    core is ``table``: each cell holds the output class for one combination of operand
    values. The chance of each class is the summed chance of its cells, where a cell's
    chance is the product of its operands' chances. The write adapter has one row for each
    class. The output is the chance-weighted sum of these rows.

    Args:
        states: The input states, each ``[..., d_i]``.
        read: One probe for each operand: ``W`` ``[values, sum of d_i]`` and ``b`` ``[values]``.
        table: Integer output classes, one dimension for each operand.
        write: The vector of each output class, ``[classes, d_model]``.

    Returns:
        The term to add, ``[..., d_model]``.

    Examples:
        >>> x = torch.tensor([[50.0, 0.0, 0.0, 50.0]])
        >>> read = [{"W": torch.eye(4)[:2], "b": torch.zeros(2)},
        ...         {"W": torch.eye(4)[2:], "b": torch.zeros(2)}]
        >>> table = torch.tensor([[0, 1], [1, 2]])  # a + b, for a and b in {0, 1}
        >>> compiled_term([x], read, table, torch.eye(3)).round().tolist()
        [[0.0, 1.0, 0.0]]
    """
    x = torch.cat(states, dim=-1)
    joint = None
    for probe in read:
        p = (x @ on(probe["W"], x).t() + on(probe["b"], x)).softmax(dim=-1)
        joint = p if joint is None else (joint.unsqueeze(-1) * p.unsqueeze(-2)).flatten(-2)
    classes = nn.functional.one_hot(on(table, x).flatten().long(), write.shape[0]).float()
    return (joint @ classes) @ on(write, x)


def compiled(ctx: _Context, ref: str, op: Op) -> None:
    """Install a ``compiled`` op: a written module with its read and write adapters (#13748).

    ``params`` holds ``read``, ``table`` and ``write``, as :func:`compiled_term` uses them.
    ``read`` is a list of probes, each ``W`` and ``b``. ``table`` is the core. ``write``
    holds one vector for each output class.
    ``inputs`` is the list of hook points that the probes read, by default the target. The
    term is added at the target, times the op's factor.

    Args:
        ctx: Shared hook context for the active patch chain.
        ref: Full ``<patch-id>:<op-id>`` ref of ``op``.
        op: The ``compiled`` operation.
    """
    (target,) = op.targets
    p = op.params
    read = [{"W": ctx.load(r["W"]), "b": ctx.load(r["b"])} for r in p["read"]]
    table, write = ctx.load(p["table"]), ctx.load(p["write"])
    inputs = list(p.get("inputs", [target]))
    stacks = {point: PassStack() for point in inputs if point != target}  # per thread (#10165)
    for point, stack in stacks.items():
        ctx.at(point, stack.push)

    def add(out: torch.Tensor) -> torch.Tensor:
        """Add the module's scaled output to ``out``.

        Args:
            out: Base tensor at ``target``.
        """
        states = [(stacks[pt].pop() if pt in stacks else out).float() for pt in inputs]
        value = compiled_term(states, read, table, write)
        return out + (ctx.factor(op, ref, value) * value).to(out.dtype)

    ctx.at(target, add)
