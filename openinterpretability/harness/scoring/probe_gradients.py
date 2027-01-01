"""The gradients of a concept's measures with respect to a residual edit (#10008).

``probe-compare --intervene`` steers several directions at the pole's layer
(``probe_steering``). The best local edit is the gradient of the measure with respect to
one vector added to the layer's output at every position. This module takes those
gradients on the training tokens. It makes steered directions and controls from them.
It also gives the first-order prediction of each direction: ``s·⟨u, g⟩``.

The run helpers that both modules use are here too. They are the hook that edits a
block's output, the padded batches, and the next token of the text at each kept position.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch

from openinterpretability.core.analysis.probing import FirstOrder, NextTokenShift
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.scoring.probing import Window

Edit = Callable[[torch.Tensor], torch.Tensor]


def _replace_output(fn: Edit):
    """A forward hook that replaces a block's output (its first item, if a tuple) by ``fn``.

    Args:
        fn: The edit to apply to the block's output.

    Returns:
        The hook, for ``register_forward_hook``.
    """

    def hook(_module, _args, output):
        """Return the block's output with ``fn`` applied.

        Args:
            _module: The block (unused).
            _args: The block's inputs (unused).
            output: The block's output: a tensor, or a tuple whose first item is one.

        Returns:
            The edited output, of the same kind.
        """
        if isinstance(output, tuple):
            return (fn(output[0]), *output[1:])
        return fn(output)

    return hook


def _next_ids(batch, rows: Sequence[int], cols: Sequence[int]) -> torch.Tensor:
    """The id of the token after each kept position, or -1 where the window ends there.

    Args:
        batch: The batch's (window, kept positions) pairs.
        rows: The batch row of each kept token.
        cols: The position of each kept token.

    Returns:
        The next ids, ``[n]``.

    Examples:
        >>> from openinterpretability.harness.scoring.probing import Window
        >>> w = Window([5, 6, 7], [False] * 3, 0)
        >>> _next_ids([(w, [0, 2])], [0, 0], [0, 2]).tolist()
        [6, -1]
    """
    return torch.tensor(
        [
            batch[r][0].ids[c + 1] if c + 1 < len(batch[r][0].ids) else -1
            for r, c in zip(rows, cols, strict=True)  # pragma: no mutate, equivalent: same len
        ],
        dtype=torch.long,  # pragma: no mutate, equivalent: Python ints become int64 anyway
    )


def _next_logp(logp: torch.Tensor, next_ids: torch.Tensor) -> torch.Tensor:
    """Each row's log-probability of its next id; NaN where the id is -1.

    Args:
        logp: Log-probabilities, ``[n, vocab]``.
        next_ids: The next ids, ``[n]``, with -1 where there is none.

    Returns:
        The log-probabilities, ``[n]``.

    Examples:
        >>> logp = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]])
        >>> _next_logp(logp, torch.tensor([1, -1])).tolist()
        [-2.0, nan]
    """
    has = next_ids >= 0
    got = logp.gather(1, next_ids.clamp(min=0)[:, None])[:, 0]
    nan = torch.full_like(got, float("nan"))  # pragma: no mutate, equivalent: "NAN" is nan
    return torch.where(has, got, nan)


def _batches(runner: NeuronHookRunner, todo, batch_size: int):
    """Yield each batch of (window, kept positions) pairs, padded, with its kept tokens.

    The kept tokens come in :func:`collect`'s order, so the scores line up with its labels.

    Args:
        runner: The model, for its pad token.
        todo: The (window, kept positions) pairs, each with at least one kept position.
        batch_size: Windows per batch.

    Yields:
        (batch, ids, mask, rows, cols): the pairs, the padded ids and attention mask
        (``[batch, seq]``), and the batch row and position of each kept token.
    """
    pad = runner.tokenizer.pad_token_id or 0
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        width = max(len(w.ids) for w, _ in batch)
        ids = torch.tensor([w.ids + [pad] * (width - len(w.ids)) for w, _ in batch])
        mask = torch.tensor([[1] * len(w.ids) + [0] * (width - len(w.ids)) for w, _ in batch])
        rows = [r for r, (_, k) in enumerate(batch) for _ in k]
        cols = [i for _, k in batch for i in k]
        yield batch, ids, mask, rows, cols


class Gradients(NamedTuple):
    """The gradients of the measures with respect to one vector added at the layer.

    Each is the gradient of a mean over the kept training tokens, at the clean model.
    """

    next_even: torch.Tensor
    """The next token's log-probability, on the positives of the even documents."""
    next_odd: torch.Tensor
    """The next token's log-probability, on the positives of the odd documents."""
    next_positive: torch.Tensor
    """The next token's log-probability, on all the positives."""
    next_negative: torch.Tensor
    """The next token's log-probability, on the negatives."""
    readout_positive: torch.Tensor
    """The last block's readout, on the positives."""
    readout_negative: torch.Tensor
    """The last block's readout, on the negatives."""


def _outcome_sums(next_logp, scores, labels, even) -> list[torch.Tensor]:
    """The sums of the measures that :class:`Gradients` averages, on one batch.

    Args:
        next_logp: Each kept token's next-token log-probability; NaN where it has none.
        scores: Each kept token's readout.
        labels: Each kept token's label.
        even: True where the token's document is even.

    Returns:
        Sums, in this order: next token on the positives of even documents, on the
        positives of odd documents, on the negatives; readout on the positives, on the
        negatives.

    Examples:
        >>> t = torch.tensor
        >>> got = _outcome_sums(
        ...     t([-1.0, -2.0, float("nan"), -4.0]), t([1.0, 2.0, 3.0, 4.0]),
        ...     t([True, True, True, False]), t([True, False, True, True]))
        >>> [float(s) for s in got]
        [-1.0, -2.0, -4.0, 6.0, 4.0]
    """
    has = ~next_logp.isnan()
    return [
        next_logp[has & labels & even].sum(),
        next_logp[has & labels & ~even].sum(),
        next_logp[has & ~labels].sum(),
        scores[labels].sum(),
        scores[~labels].sum(),
    ]


def _outcome_counts(next_ids, labels, even) -> list[int]:
    """How many kept tokens each sum of :func:`_outcome_sums` adds up.

    Args:
        next_ids: Each kept token's next id; -1 where it has none.
        labels: Each kept token's label.
        even: True where the token's document is even.

    Returns:
        The counts, in :func:`_outcome_sums`'s order.

    Examples:
        >>> t = torch.tensor
        >>> _outcome_counts(t([5, 6, -1, 7]), t([True, True, True, False]),
        ...                 t([True, False, True, True]))
        [1, 1, 1, 3, 1]
    """
    has = next_ids >= 0
    return [
        int((has & labels & even).sum()),
        int((has & labels & ~even).sum()),
        int((has & ~labels).sum()),
        int(labels.sum()),
        int((~labels).sum()),
    ]


def _batch_grads(runner, layer, delta, direction, ids, mask, at, kept) -> list[torch.Tensor]:
    """The gradients of :func:`_outcome_sums` on one batch, with respect to ``delta``.

    Args:
        runner: The model.
        layer: The block whose output ``delta`` is added to.
        delta: The zero vector that the gradients are taken with respect to.
        direction: The readout direction, on the model's device.
        ids: The padded token ids, ``[batch, seq]``.
        mask: The attention mask, ``[batch, seq]``.
        at: The (rows, columns) of the kept tokens.
        kept: Each kept token's (next id, label, even document), as tensors.

    Returns:
        The gradients, as float32 on the CPU, in :func:`_outcome_sums`'s order.
    """
    seen: dict[str, torch.Tensor] = {}

    def record(_module, _args, output):
        """Keep the last block's output at the kept positions, in the graph.

        Args:
            _module: The block (unused).
            _args: The block's inputs (unused).
            output: The block's output: a tensor, or a tuple whose first item is one.
        """
        out = output[0] if isinstance(output, tuple) else output
        seen["last"] = out[at].float()

    handles = [
        runner.layers[layer].register_forward_hook(
            _replace_output(lambda x: x + delta.to(x.dtype))
        ),
        runner.layers[runner.n_layers - 1].register_forward_hook(record),
    ]
    try:
        with torch.enable_grad():
            on_device = ids.to(runner.device)  # pragma: no mutate, equivalent on the CPU
            logits = runner.forward({"input_ids": on_device, "attention_mask": mask})
            logp = logits[at].float().log_softmax(-1)
            # The pragma: a move to no device is equivalent on the CPU, where the tests run.
            next_ids, labels, even = (t.to(logp.device) for t in kept)  # pragma: no mutate
            # One backward pass per measure: autograd.grad of a list would add them up.
            sums = _outcome_sums(_next_logp(logp, next_ids), seen["last"] @ direction, labels, even)
            return [
                torch.autograd.grad(total, delta, retain_graph=True)[0].float().cpu()
                for total in sums
            ]
    finally:
        for handle in handles:
            handle.remove()


def outcome_gradients(
    runner: NeuronHookRunner,
    layer: int,
    wins: Sequence[Window],
    keep: Sequence[Sequence[int]],
    readout: torch.Tensor,
    batch_size: int = 8,  # pragma: no mutate, equivalent: the batches add to the same sums
) -> Gradients:
    """The gradient of each measure with respect to one vector added after ``layer``.

    The vector is added to the block's output at every position, as the steering edits
    add a direction. It is zero, so each gradient is taken at the clean model. Each
    batch runs forward once and backward once per measure. The model's weights get no
    gradient.

    Args:
        runner: The model.
        layer: The block whose output the vector is added to.
        wins: The training windows.
        keep: The positions to read in each window, as :func:`choose_tokens` gives them.
        readout: The direction that the last block's output is projected on.
        batch_size: Windows per forward pass.

    Returns:
        The gradients, as float32 on the CPU. A measure with no token has a zero gradient.
    """
    # The pragma: the tests run on the CPU, where no device is the same device, and
    # float32 is the default dtype.
    at_device = {"device": runner.device, "dtype": torch.float32}  # pragma: no mutate
    delta = torch.zeros(len(readout), **at_device, requires_grad=True)
    direction = readout.float().to(runner.device)  # pragma: no mutate, equivalent on the CPU
    totals = [torch.zeros(len(readout), dtype=torch.float32) for _ in range(5)]
    counts = [0] * 5
    pairs = zip(wins, keep, strict=True)  # pragma: no mutate, equivalent: same len
    todo = [(w, k) for w, k in pairs if k]
    for batch, ids, mask, rows, cols in _batches(runner, todo, batch_size):
        next_ids = _next_ids(batch, rows, cols)
        at = zip(rows, cols, strict=True)  # pragma: no mutate, equivalent: same len
        labels = torch.tensor([batch[r][0].labels[c] for r, c in at])
        even = torch.tensor([batch[r][0].document % 2 == 0 for r in rows])
        # The sums are divided by the token counts only at the end, so the batches add.
        kept = (next_ids, labels, even)
        grads = _batch_grads(runner, layer, delta, direction, ids, mask, (rows, cols), kept)
        added = zip(totals, grads, strict=True)  # pragma: no mutate, equivalent: same len
        totals = [t + g for t, g in added]
        seen = zip(counts, _outcome_counts(*kept), strict=True)  # pragma: no mutate, equivalent
        counts = [a + b for a, b in seen]
    sized = zip(totals, counts, strict=True)  # pragma: no mutate, equivalent: same len
    even_g, odd_g, neg_g, ro_pos, ro_neg = (t / max(n, 1) for t, n in sized)
    return Gradients(
        next_even=even_g,
        next_odd=odd_g,
        next_positive=(totals[0] + totals[1]) / max(counts[0] + counts[1], 1),
        next_negative=neg_g,
        readout_positive=ro_pos,
        readout_negative=ro_neg,
    )


def gradient_directions(grads: Gradients) -> dict[str, torch.Tensor]:
    """The gradient directions and their controls, by name.

    Args:
        grads: The output of :func:`outcome_gradients`.

    Returns:
        "gradient" (the next token on the positives), "gradient_readout" (the readout's
        two class means, weighted equally), "gradient_reversed" (minus "gradient") and
        "gradient_half" (the even documents' gradient minus the odd ones').

    Examples:
        >>> t = torch.tensor
        >>> g = Gradients(t([1.0, 0.0]), t([0.0, 1.0]), t([0.5, 0.5]), t([9.0, 9.0]),
        ...               t([2.0, 0.0]), t([0.0, 4.0]))
        >>> got = gradient_directions(g)
        >>> [(k, v.tolist()) for k, v in got.items()][:2]
        [('gradient', [0.5, 0.5]), ('gradient_readout', [2.0, 4.0])]
        >>> [(k, v.tolist()) for k, v in got.items()][2:]
        [('gradient_reversed', [-0.5, -0.5]), ('gradient_half', [1.0, -1.0])]
    """
    return {
        "gradient": grads.next_positive,
        "gradient_readout": grads.readout_positive + grads.readout_negative,
        "gradient_reversed": -grads.next_positive,
        "gradient_half": grads.next_even - grads.next_odd,
    }


def first_order(unit: torch.Tensor, grads: Gradients, size: float, gap: float) -> FirstOrder:
    """The first-order prediction of raising and lowering ``unit`` by ``size``.

    Raising adds ``size·unit``, so a measure with gradient ``g`` moves by ``size·⟨unit, g⟩``.
    Lowering moves it by minus that.

    Args:
        unit: The direction, of norm 1.
        grads: The output of :func:`outcome_gradients`.
        size: The steering size.
        gap: The clean readout's gap on the held-out tokens, that the shifts are shares of.

    Returns:
        The prediction.

    Examples:
        >>> t = torch.tensor
        >>> g = Gradients(t([0.0, 0.0]), t([0.0, 0.0]), t([1.0, 0.0]), t([0.0, 3.0]),
        ...               t([4.0, 0.0]), t([0.0, 2.0]))
        >>> p = first_order(t([0.6, 0.8]), g, size=2.0, gap=4.0)
        >>> round(p.raise_shift, 4), round(p.lower_shift, 4)
        (0.8, 1.2)
        >>> [round(x, 4) for x in (p.raise_next.positive, p.raise_next.negative)]
        [1.2, 4.8]
        >>> round(p.lower_next.positive, 4), round(p.lower_next.negative, 4)
        (-1.2, -4.8)
    """

    def step(g: torch.Tensor) -> float:
        """The change that adding ``size·unit`` makes to a measure with gradient ``g``.

        Args:
            g: The measure's gradient.

        Returns:
            ``size·⟨unit, g⟩``.
        """
        return size * float(unit.float() @ g.float())

    pos, neg = step(grads.next_positive), step(grads.next_negative)
    return FirstOrder(
        raise_shift=step(grads.readout_negative) / gap,
        lower_shift=step(grads.readout_positive) / gap,
        raise_next=NextTokenShift(positive=pos, negative=neg),
        lower_next=NextTokenShift(positive=-pos, negative=-neg),
    )
