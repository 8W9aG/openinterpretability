"""Sister heads: the heads of another model whose strength tracks a head's (#4438).

This is the pole search of :mod:`openinterpretability.harness.readouts.sisters`, for attention
heads. Both models read the same corpus, and they are compared at *shared boundaries*:
token ends that both tokenizations share. A text's first token is left out.

A head has no sign, so its series is its strength, ``|W_O,h (z_t − z̄_h)|``
(``docs/PROTOCOL.md`` §1). ``z̄_h`` is the head's mean output over the corpus, from a first
pass, with each text's first token left out. A second pass gives the strength of every head
of every layer at every position, one column each. A model has at most a few hundred heads,
so the matrix fits in memory. Each model is read once, and each pair of models takes the
rows of their shared boundaries. So the correlations are exact.

``rotated`` puts a match in context, as for poles. Each layer is turned by a Haar-random
rotation ``R`` of its concatenated head outputs, and ``W_O`` by ``R^T``. So the layer's
write is the same, but it is cut into pseudo-heads that aren't the model's own. The second
pass gives their strengths too. ``rotated`` is the best correlation that the source head
reaches with a pseudo-head of its first match's layer.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from openinterpretability.harness.readouts.sisters import rotation, shared_boundaries
from openinterpretability.harness.scanning.scan import BATCH_TOKENS, plan_batches

Head = tuple[int, int]  # (layer, head)


@dataclass(frozen=True)
class Doc:
    """One text as one model reads it, and the positions where it is paired."""

    ids: list[int]
    positions: list[int]


def model_docs(tokens: Sequence) -> list[Doc]:
    """Each text as one model reads it, with every position but the first.

    Args:
        tokens: Each text's :class:`~openinterpretability.harness.readouts.sisters.Tokens`.

    Returns:
        One :class:`Doc` per text, in order.

    >>> from openinterpretability.harness.readouts.sisters import Tokens
    >>> model_docs([Tokens([1, 2, 3], [1, 2, 3])])[0].positions
    [1, 2]
    """
    return [Doc(t.ids, list(range(1, len(t.ids)))) for t in tokens]


def paired_rows(tokens_a: Sequence, tokens_b: Sequence) -> tuple[torch.Tensor, torch.Tensor]:
    """The rows of two models' :func:`model_docs` matrices where both read the same text.

    Args:
        tokens_a: Each text's tokens in the first model.
        tokens_b: The same texts' tokens in the other model, in the same order.

    Returns:
        Row indices into each model's matrix. Each pair of rows is one shared boundary,
        as :func:`.sisters.shared_boundaries` finds them.

    >>> from openinterpretability.harness.readouts.sisters import Tokens as T
    >>> one = [T([1, 2], [1, 2])]
    >>> [r.tolist() for r in paired_rows(one, one)]
    [[0], [0]]
    """
    rows_a, rows_b, start_a, start_b = [], [], 0, 0
    for x, y in zip(tokens_a, tokens_b, strict=True):
        pos_a, pos_b = shared_boundaries(x.ends, y.ends)
        rows_a += [start_a + p - 1 for p in pos_a]  # model_docs leave position 0 out
        rows_b += [start_b + p - 1 for p in pos_b]
        start_a, start_b = start_a + max(len(x.ids) - 1, 0), start_b + max(len(y.ids) - 1, 0)
    return torch.tensor(rows_a, dtype=torch.long), torch.tensor(rows_b, dtype=torch.long)


def paired_sizes(tokens_a: Sequence, tokens_b: Sequence) -> list[int]:
    """The number of :func:`paired_rows` of each text, in order.

    Args:
        tokens_a: Each text's tokens in the first model.
        tokens_b: The same texts' tokens in the other model, in the same order.

    Returns:
        One count per text. The counts add up to the number of paired rows.

    >>> from openinterpretability.harness.readouts.sisters import Tokens
    >>> paired_sizes([Tokens([1, 2], [1, 2])], [Tokens([3, 4], [1, 2])])
    [1]
    """
    pairs = zip(tokens_a, tokens_b, strict=True)
    return [len(shared_boundaries(x.ends, y.ends)[0]) for x, y in pairs]


def shift_rows(sizes: Sequence[int], generator: torch.Generator) -> torch.Tensor:
    """A circular shift of the rows inside each text, for the null of the mutual test (#7745).

    Each text's rows turn by an offset from a quarter to three quarters of its length. So a
    shifted series keeps its own autocorrelation, never pairs two texts, and is not the
    series moved by a few tokens.

    Args:
        sizes: The rows of each text, in order (:func:`paired_sizes`).
        generator: The random source of the offsets.

    Returns:
        A permutation of ``range(sum(sizes))``. Row ``i`` of a shifted matrix is row
        ``out[i]`` of the matrix.

    >>> shift_rows([2, 1], torch.Generator().manual_seed(0)).tolist()
    [1, 0, 2]
    """
    parts, start = [torch.zeros(0, dtype=torch.long)], 0
    for size in sizes:
        low = max(1, size // 4)
        high = max(low, 3 * size // 4)
        offset = int(torch.randint(low, high + 1, (1,), generator=generator))
        parts.append(start + (torch.arange(size) + offset) % max(size, 1))
        start += size
    return torch.cat(parts)


def mutual_heads(s_a: torch.Tensor, s_b: torch.Tensor) -> torch.Tensor:
    """For each column of ``s_a``: whether its best match in ``s_b`` has it as best back.

    Args:
        s_a: ``[n, A]`` strengths of the source model.
        s_b: ``[n, B]`` strengths of the other model, over the same rows.

    Returns:
        ``[A]`` booleans.

    >>> mutual_heads(torch.eye(3)[:, :2], torch.eye(3)[:, [1, 2]]).tolist()
    [False, True]
    """
    r = pearson(s_a, s_b)
    forward = r.argmax(1)
    return r.argmax(0)[forward] == torch.arange(s_a.shape[1])


def _outputs(runner, docs: Sequence[Doc]) -> dict[int, torch.Tensor]:
    """Every layer's concatenated head outputs at the docs' positions: ``{layer: [n, H·d]}``.

    Args:
        runner: The model's ``NeuronHookRunner``.
        docs: The texts of one forward pass, right-padded to the longest.
    """
    width = max(len(d.ids) for d in docs)
    # Right padding sits after every read position, and the mask hides it from them.
    tok = runner.tokenizer
    pad = getattr(tok, "pad_token_id", None) or 0  # pragma: no mutate, equivalent: see above
    ids = torch.tensor([d.ids + [pad] * (width - len(d.ids)) for d in docs])
    mask = torch.tensor([[1] * len(d.ids) + [0] * (width - len(d.ids)) for d in docs])
    rows = [(row, p) for row, d in enumerate(docs) for p in d.positions]
    # head_strengths drops a doc with no position, so rows is never empty, and ints are long.
    index = torch.tensor(rows, dtype=torch.long).reshape(
        -1, 2
    )  # pragma: no mutate, equivalent: see above
    out: dict[int, torch.Tensor] = {}

    def capture(layer: int):
        """The hook that keeps ``layer``'s outputs at the positions.

        Args:
            layer: The layer.
        """

        def take(z: torch.Tensor) -> None:
            """Keep the rows of ``z``, and change nothing in the forward pass.

            Args:
                z: The layer's concatenated head outputs, ``[batch, seq, H·d]``.
            """
            out[layer] = z[index[:, 0], index[:, 1]].float().cpu()

        return take

    # One forward pass reads every layer. A hook that returns None leaves its input as it is.
    hooks = {layer: capture(layer) for layer in range(runner.n_layers)}
    inputs = {"input_ids": ids.to(runner.device), "attention_mask": mask.to(runner.device)}
    with torch.no_grad():
        runner.run_with_interventions(inputs, head_interventions=hooks)
    return out


def _groups(docs: Sequence[Doc], batch_tokens: int):
    """Yield the docs in groups of at most ``batch_tokens`` padded tokens.

    Args:
        docs: The texts.
        batch_tokens: The padded tokens of one group.
    """
    start = 0
    for size in plan_batches([len(d.ids) for d in docs], batch_tokens):
        yield docs[start : start + size]
        start += size


def head_weights(runner, layer: int) -> torch.Tensor:
    """Every head's ``W_O`` in ``layer``: ``[n_heads, d_model, head_dim]``, in float32 on the CPU.

    Args:
        runner: The model's ``NeuronHookRunner``.
        layer: The layer.

    Returns:
        The heads' output weights, stacked.

    >>> import types, torch
    >>> runner = types.SimpleNamespace(n_heads=2, head_output_weights=lambda l, h: torch.eye(2))
    >>> head_weights(runner, 0).shape
    torch.Size([2, 2, 2])
    """
    return (
        torch.stack([runner.head_output_weights(layer, h) for h in range(runner.n_heads)])
        .float()
        .cpu()
    )  # the outputs and the rotations are on the CPU, whatever the device


def strengths_of(z: torch.Tensor, mean, weights: torch.Tensor) -> torch.Tensor:
    """``|W_O,h (z_h − z̄_h)|`` for each head h: ``[n, H·d]`` outputs → ``[n, H]``.

    Args:
        z: The layer's concatenated head outputs, ``[n, H·d]``.
        mean: Their mean, ``[H·d]``, or 0 for outputs that are already centred.
        weights: The heads' ``W_O`` (:func:`head_weights`), ``[H, d_model, d]``.

    Returns:
        Each head's strength at each row.

    >>> import torch
    >>> strengths_of(torch.tensor([[3.0, 4.0]]), torch.zeros(2), torch.eye(2)[None])
    tensor([[5.]])
    """
    heads, _, dim = weights.shape
    centred = (z - mean).reshape(z.shape[0], heads, dim)
    writes = torch.einsum(
        "nhd,hed->nhe", centred, weights
    )  # pragma: no mutate, equivalent: einsum labels ignore case
    return writes.norm(dim=-1)


def _means(runner, docs: Sequence[Doc], batch_tokens: int) -> dict[int, torch.Tensor]:
    """The first pass: each layer's mean head output ``[H·d]`` over the docs' positions.

    Args:
        runner: The model's ``NeuronHookRunner``.
        docs: The texts and their positions.
        batch_tokens: The padded tokens of one forward pass.
    """
    sums: dict[int, torch.Tensor] = {}
    count = 0
    for group in _groups(docs, batch_tokens):
        for layer, z in _outputs(runner, group).items():
            sums[layer] = sums.get(layer, 0) + z.sum(0)
        count += sum(len(d.positions) for d in group)
    return {layer: total / max(count, 1) for layer, total in sums.items()}


def turned_weights(weights: torch.Tensor, turn: torch.Tensor) -> torch.Tensor:
    """The pseudo-heads' ``W_O``: the layer's ``W_O R^T``, cut into heads of the same width.

    Args:
        weights: The heads' ``W_O`` (:func:`head_weights`), ``[H, d_model, d]``.
        turn: An orthogonal ``R``, ``[H·d, H·d]``.

    Returns:
        ``[H, d_model, d]``. With the outputs turned too, ``(W_O R^T)(R z) = W_O z``.

    >>> import torch
    >>> turned_weights(torch.eye(2)[None], torch.eye(2)).tolist()
    [[[1.0, 0.0], [0.0, 1.0]]]
    """
    heads, d_model, dim = weights.shape
    full = weights.permute(1, 0, 2).reshape(d_model, heads * dim)  # W_O of the whole layer
    return (full @ turn.T).reshape(d_model, heads, dim).permute(1, 0, 2)


def head_strengths(runner, docs: Sequence[Doc], name: str, batch_tokens: int = BATCH_TOKENS):
    """Every head's strength at the docs' positions, and every rotated pseudo-head's.

    The first pass takes each layer's mean output, and the second the strengths. Each
    layer's rotation is seeded by ``name`` and the layer (:func:`.sisters.rotation`).

    Args:
        runner: The model's ``NeuronHookRunner``.
        docs: The texts and the positions to read (:func:`model_docs`).
        name: The model's name, which seeds the rotations.
        batch_tokens: The padded tokens of one forward pass.

    Returns:
        Two ``[n, layers × heads]`` matrices, column ``layer × heads + head``: the heads'
        strengths, and those of each layer's pseudo-heads.
    """
    docs = [d for d in docs if d.positions]  # a text of one token has no row
    means = _means(runner, docs, batch_tokens)
    weights = {layer: head_weights(runner, layer) for layer in means}
    turns = {layer: rotation(name, layer, means[layer].numel()) for layer in means}
    turned = {layer: turned_weights(weights[layer], turns[layer]) for layer in means}
    real, rotated = [], []
    for group in _groups(docs, batch_tokens):  # the second pass
        found = _outputs(runner, group)
        layers = sorted(found)
        centred = {n: found[n] - means[n] for n in layers}
        real.append(torch.cat([strengths_of(centred[n], 0, weights[n]) for n in layers], 1))
        rotated.append(torch.cat(
            [strengths_of(centred[n] @ turns[n].T, 0, turned[n]) for n in layers], 1
        ))  # fmt: skip
    return torch.cat(real), torch.cat(rotated)


def pearson(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The Pearson correlation of each column of ``x`` with each column of ``y``.

    Args:
        x: ``[n, P]`` series.
        y: ``[n, C]`` series over the same rows.

    Returns:
        ``[P, C]`` correlations, 0 where a column is constant.

    >>> import torch
    >>> x = torch.arange(3.0)[:, None]
    >>> round(pearson(x, 2 * x).item(), 6)
    1.0
    """
    a, b = x.double() - x.double().mean(0), y.double() - y.double().mean(0)
    scale = a.norm(dim=0)[:, None] * b.norm(dim=0)[None, :]
    return torch.where(scale > 1e-12, (a.T @ b) / scale.clamp(min=1e-300), torch.zeros_like(scale))


def head_of(column: int, heads: int) -> Head:
    """The ``(layer, head)`` of a strength column.

    Args:
        column: The column, ``layer × heads + head``.
        heads: The model's heads per layer.

    Returns:
        The head.

    >>> head_of(13, 12)
    (1, 1)
    """
    return divmod(column, heads)
