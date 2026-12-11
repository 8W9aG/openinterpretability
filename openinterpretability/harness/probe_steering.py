"""Steering and projection tests of a concept's residual directions, read downstream.

Representation Engineering (Zou et al., 2023, section 5.1) found that the direction
that best predicts a concept can change behaviour least. Correlation alone can't rank
directions, so this module runs two of its tests on each direction at the pole's layer:

* *termination*: project the direction out of the residual stream at every position;
* *manipulation*: add it to, or subtract it from, the stream at every position.

The concept's measure is a readout downstream: the mass-mean direction of the last
block's output, fitted on the clean training tokens. The next-token KL from the clean
run shows how much each edit changes the model's output as a whole. The behavioural
measure is the change in the log-probability of the text's own next token. It is
measured on the positive tokens and on the negatives, apart.

Random unit directions are the control. They are steered and projected at the same
size. An effect that they also give is general damage, not the concept (#8687).

The gradient of each measure, with respect to one vector added at every position, is
the best local edit (#10008). It is a steered direction too. For every direction, its
inner product with the gradients gives a first-order prediction of what the raise and
lower edits do. Those edits are also run at a small size, where the prediction holds.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch

from openinterpretability.core.probing import (
    RANDOM_DIRECTIONS,
    SMALL_STEP_SHARE,
    CausalTests,
    DirectionEffect,
    FirstOrder,
    NextTokenShift,
    SmallStep,
)
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.probing import (
    TokenSet,
    Window,
    auroc,
    collect,
    cosine,
    mass_mean,
)

Edit = Callable[[torch.Tensor], torch.Tensor]


def edits(unit: torch.Tensor, size: float) -> dict[str, Edit]:
    """The three edits of one unit direction: project it out, add it, subtract it.

    Each edit casts the direction to the activation's dtype and device.

    Args:
        unit: The direction, of norm 1, in the residual stream.
        size: The norm that the "raise" edit adds and the "lower" edit subtracts.

    Returns:
        The edits "termination", "raise" and "lower", by name.

    Examples:
        >>> fns = edits(torch.tensor([0.0, 1.0]), size=2.0)
        >>> x = torch.tensor([3.0, 4.0])
        >>> [fns[k](x).tolist() for k in ("termination", "raise", "lower")]
        [[3.0, 0.0], [3.0, 6.0], [3.0, 2.0]]
    """

    def u(x: torch.Tensor) -> torch.Tensor:
        """The direction on ``x``'s device and in its dtype.

        Args:
            x: The activation that the edit changes.

        Returns:
            The unit direction.
        """
        return unit.to(x.device, x.dtype)

    return {
        "termination": lambda x: x - (x @ u(x))[..., None] * u(x),
        "raise": lambda x: x + size * u(x),
        "lower": lambda x: x - size * u(x),
    }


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


def _readout_run(runner: NeuronHookRunner, layer: int, ids, mask, fn: Edit | None, at):
    """Run the model with ``fn`` on ``layer``'s output, and read it at the positions ``at``.

    Only the positions ``at`` leave the device. The logits of a whole batch can be
    hundreds of megabytes, so copying them all to the CPU is slow.

    Args:
        runner: The model.
        layer: The block whose output ``fn`` edits.
        ids: The token ids, ``[batch, seq]``.
        mask: The attention mask, ``[batch, seq]``.
        fn: The edit, or None for a clean run.
        at: The (rows, columns) of the positions to read.

    Returns:
        The last block's output and the next-token log-probabilities at ``at``, both
        as float32 on the CPU.
    """
    seen: dict[str, torch.Tensor] = {}

    def record(_module, _args, output):
        """Keep the last block's output.

        Args:
            _module: The block (unused).
            _args: The block's inputs (unused).
            output: The block's output: a tensor, or a tuple whose first item is one.
        """
        out = output[0] if isinstance(output, tuple) else output
        seen["last"] = out.detach()[at].float().cpu()

    handles = []
    if fn is not None:  # registered first, so the recorder sees the edit at the last block
        handles.append(runner.layers[layer].register_forward_hook(_replace_output(fn)))
    handles.append(runner.layers[runner.n_layers - 1].register_forward_hook(record))
    try:
        logits = runner.forward({"input_ids": ids.to(runner.device), "attention_mask": mask})
    finally:
        for handle in handles:
            handle.remove()
    return seen["last"], logits.detach()[at].float().log_softmax(-1).cpu()


class Measured(NamedTuple):
    """One run's measures at the kept tokens, in :func:`collect`'s order."""

    scores: torch.Tensor
    """The readout of each kept token."""
    kl: float
    """The mean next-token KL from the clean run (0 for the clean run)."""
    next_logp: torch.Tensor
    """The log-probability of each kept token's next token in the text; NaN where the
    window has no next token."""


def _next_ids(batch, rows: Sequence[int], cols: Sequence[int]) -> torch.Tensor:
    """The id of the token after each kept position, or -1 where the window ends there.

    Args:
        batch: The batch's (window, kept positions) pairs.
        rows: The batch row of each kept token.
        cols: The position of each kept token.

    Returns:
        The next ids, ``[n]``.

    Examples:
        >>> from openinterpretability.harness.probing import Window
        >>> w = Window([5, 6, 7], [False] * 3, 0)
        >>> _next_ids([(w, [0, 2])], [0, 0], [0, 2]).tolist()
        [6, -1]
    """
    return torch.tensor(
        [
            batch[r][0].ids[c + 1] if c + 1 < len(batch[r][0].ids) else -1
            for r, c in zip(rows, cols, strict=True)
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


@torch.no_grad()
def readout_scores(
    runner: NeuronHookRunner,
    wins: Sequence[Window],
    keep: Sequence[Sequence[int]],
    layer: int,
    readout: torch.Tensor,
    variants: dict[str, Edit],
    batch_size: int = 8,
) -> dict[str, Measured]:
    """Return the readout at the kept positions under each edit, with its KL and next token.

    The KL is from the clean run's next-token distribution. Each batch runs clean once,
    then once per edit, so no run keeps the logits of every token.

    Args:
        runner: The model.
        wins: The windows.
        keep: The positions to read in each window, as :func:`choose_tokens` gives them.
        layer: The block whose output each edit changes.
        readout: The direction that the last block's output is projected on.
        variants: The edits, by name.
        batch_size: Windows per forward pass.

    Returns:
        For "clean" and each edit's name: its :class:`Measured`.
    """
    names = ["clean", *variants]
    scores: dict[str, list[torch.Tensor]] = {k: [] for k in names}
    nexts: dict[str, list[torch.Tensor]] = {k: [] for k in names}
    kl = dict.fromkeys(variants, 0.0)
    todo = [(w, k) for w, k in zip(wins, keep, strict=True) if k]
    for batch, ids, mask, rows, cols in _batches(runner, todo, batch_size):
        next_ids = _next_ids(batch, rows, cols)
        last, clean = _readout_run(runner, layer, ids, mask, None, (rows, cols))
        scores["clean"].append(last @ readout)
        nexts["clean"].append(_next_logp(clean, next_ids))
        for name, fn in variants.items():
            last, edited = _readout_run(runner, layer, ids, mask, fn, (rows, cols))
            scores[name].append(last @ readout)
            nexts[name].append(_next_logp(edited, next_ids))
            # KL(clean ‖ edited); clamped, because rounding can make a near-zero KL negative.
            kl[name] += float((clean.exp() * (clean - edited)).sum(-1).clamp(min=0).sum())
    n = sum(len(k) for _, k in todo)
    return {
        name: Measured(torch.cat(scores[name]), kl.get(name, 0.0) / n, torch.cat(nexts[name]))
        for name in names
    }


def next_token_shift(
    clean: torch.Tensor, edited: torch.Tensor, labels: torch.Tensor
) -> NextTokenShift | None:
    """The mean change in the next token's log-probability, on each class.

    Args:
        clean: The clean run's next-token log-probabilities, NaN where there is none.
        edited: The edited run's, in the same order.
        labels: The tokens' labels.

    Returns:
        The shift, or None if a class has no token with a next token.

    Examples:
        >>> t = torch.tensor
        >>> nan = float("nan")
        >>> next_token_shift(t([-1.0, -2.0, nan]), t([-3.0, -2.5, nan]), t([True, False, False]))
        NextTokenShift(positive=-2.0, negative=-0.5)
        >>> next_token_shift(t([nan, -2.0]), t([nan, -2.5]), t([True, False])) is None
        True
    """
    delta = edited - clean
    has = ~delta.isnan()
    pos, neg = delta[has & labels], delta[has & ~labels]
    if not len(pos) or not len(neg):
        return None
    return NextTokenShift(positive=float(pos.mean()), negative=float(neg.mean()))


def direction_effect(
    name: str,
    unit: torch.Tensor,
    mass_mean_unit: torch.Tensor,
    got: dict[str, Measured],
    labels: torch.Tensor,
) -> DirectionEffect:
    """Turn one direction's readouts into shares of the clean gap.

    A name ``random:<seed>`` is a random direction with that seed.

    Args:
        name: The direction's name, as in ``got``'s keys ``<name>:<edit>``.
        unit: The direction, of norm 1.
        mass_mean_unit: The mass-mean direction, of norm 1.
        got: The output of :func:`readout_scores`.
        labels: The held-out tokens' labels.

    Returns:
        The direction's effect.

    Examples:
        >>> t = torch.tensor
        >>> lp = t([-1.0, -1.0])
        >>> got = {"clean": Measured(t([2.0, 0.0]), 0.0, lp)}
        >>> got["random:4:termination"] = Measured(t([1.0, -0.5]), 0.1, t([-2.0, -1.5]))
        >>> got["random:4:raise"] = Measured(t([3.0, 1.0]), 0.2, lp)
        >>> got["random:4:lower"] = Measured(t([0.5, -1.0]), 0.3, lp)
        >>> e = direction_effect("random:4", t([1.0, 0.0]), t([0.6, 0.8]), got, t([True, False]))
        >>> e.direction, e.seed, e.cosine_to_mass_mean
        ('random', 4, 0.6...)
        >>> e.termination_gap, e.raise_shift, e.lower_shift, e.lower_kl
        (0.75, 0.5, 0.75, 0.3)
        >>> e.termination_next
        NextTokenShift(positive=-1.0, negative=-0.5)
    """
    clean = got["clean"]
    gap = float(clean.scores[labels].mean() - clean.scores[~labels].mean())
    cut, raised, lowered = (got[f"{name}:{k}"] for k in ("termination", "raise", "lower"))
    kind, _, seed = name.partition(":")
    return DirectionEffect(
        direction=kind,
        seed=int(seed) if seed else None,
        cosine_to_mass_mean=cosine(unit, mass_mean_unit),
        termination_gap=float(cut.scores[labels].mean() - cut.scores[~labels].mean()) / gap,
        termination_auroc=auroc(cut.scores, labels),
        raise_shift=float(raised.scores[~labels].mean() - clean.scores[~labels].mean()) / gap,
        lower_shift=float(clean.scores[labels].mean() - lowered.scores[labels].mean()) / gap,
        termination_kl=cut.kl,
        raise_kl=raised.kl,
        lower_kl=lowered.kl,
        termination_next=next_token_shift(clean.next_logp, cut.next_logp, labels),
        raise_next=next_token_shift(clean.next_logp, raised.next_logp, labels),
        lower_next=next_token_shift(clean.next_logp, lowered.next_logp, labels),
    )


def random_directions(width: int, seeds: Sequence[int]) -> dict[str, torch.Tensor]:
    """Random unit directions, one per seed, drawn from a standard normal: the control.

    Args:
        width: The residual stream's width.
        seeds: The seeds, one per direction.

    Returns:
        The directions, by the name ``random:<seed>``.

    Examples:
        >>> got = random_directions(4, [0, 1])
        >>> list(got), [round(float(v.norm()), 4) for v in got.values()]
        (['random:0', 'random:1'], [1.0, 1.0])
        >>> torch.equal(got["random:0"], random_directions(4, [0])["random:0"])
        True
    """
    out = {}
    for seed in seeds:
        v = torch.randn(width, generator=torch.Generator().manual_seed(seed))
        out[f"random:{seed}"] = v / v.norm()
    return out


def covariance_directions(residual: torch.Tensor, seeds: Sequence[int]) -> dict[str, torch.Tensor]:
    """Random unit directions drawn from the activations' covariance: the stronger control.

    A uniform direction mostly points where the activations vary little: a weak control
    (#9231). Each direction here is ``Xcᵀz``, with ``Xc`` the centred activations and ``z``
    one standard normal value per token. ``Xcᵀz`` is normal with covariance ``n·Σ``.

    Args:
        residual: The clean activations at the layer, one row per token ([n, width]).
        seeds: The seeds, one per direction.

    Returns:
        The unit directions, by the name ``random_cov:<seed>``.

    Examples:
        >>> x = torch.tensor([[1.0, 0.0], [3.0, 0.0], [5.0, 0.0]])  # varies on axis 0 only
        >>> got = covariance_directions(x, [0, 1])
        >>> list(got), [[round(abs(float(c)), 4) for c in v] for v in got.values()]
        (['random_cov:0', 'random_cov:1'], [[1.0, 0.0], [1.0, 0.0]])
    """
    centred = residual.float().cpu()
    centred = centred - centred.mean(dim=0)
    out = {}
    for seed in seeds:
        z = torch.randn(len(centred), generator=torch.Generator().manual_seed(seed))
        v = centred.T @ z
        out[f"random_cov:{seed}"] = v / v.norm()
    return out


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


def outcome_gradients(
    runner: NeuronHookRunner,
    layer: int,
    wins: Sequence[Window],
    keep: Sequence[Sequence[int]],
    readout: torch.Tensor,
    batch_size: int = 8,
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
    delta = torch.zeros(len(readout), device=runner.device, dtype=torch.float32, requires_grad=True)
    direction = readout.float().to(runner.device)
    totals = [torch.zeros(len(readout), dtype=torch.float32) for _ in range(5)]
    counts = [0] * 5
    todo = [(w, k) for w, k in zip(wins, keep, strict=True) if k]
    for batch, ids, mask, rows, cols in _batches(runner, todo, batch_size):
        next_ids = _next_ids(batch, rows, cols)
        labels = torch.tensor([batch[r][0].labels[c] for r, c in zip(rows, cols, strict=True)])
        even = torch.tensor([batch[r][0].document % 2 == 0 for r in rows])
        seen: dict[str, torch.Tensor] = {}

        def record(_module, _args, output):
            """Keep the last block's output at the kept positions, in the graph.

            Args:
                _module: The block (unused).
                _args: The block's inputs (unused).
                output: The block's output: a tensor, or a tuple whose first item is one.
            """
            out = output[0] if isinstance(output, tuple) else output
            seen["last"] = out[rows, cols].float()  # noqa: B023 -- the hook runs in this loop

        handles = [
            runner.layers[layer].register_forward_hook(
                _replace_output(lambda x: x + delta.to(x.dtype))
            ),
            runner.layers[runner.n_layers - 1].register_forward_hook(record),
        ]
        try:
            with torch.enable_grad():
                logits = runner.forward(
                    {"input_ids": ids.to(runner.device), "attention_mask": mask}
                )
                logp = logits[rows, cols].float().log_softmax(-1)
                sums = _outcome_sums(
                    _next_logp(logp, next_ids.to(logp.device)),
                    seen["last"] @ direction,
                    labels.to(logp.device),
                    even.to(logp.device),
                )
                for i, total in enumerate(sums):
                    (grad,) = torch.autograd.grad(total, delta, retain_graph=True)
                    totals[i] += grad.float().cpu()
        finally:
            for handle in handles:
                handle.remove()
        counts = [
            a + b for a, b in zip(counts, _outcome_counts(next_ids, labels, even), strict=True)
        ]
    even_g, odd_g, neg_g, ro_pos, ro_neg = (
        t / max(n, 1) for t, n in zip(totals, counts, strict=True)
    )
    n_pos = max(counts[0] + counts[1], 1)
    return Gradients(
        next_even=even_g,
        next_odd=odd_g,
        next_positive=(totals[0] + totals[1]) / n_pos,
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
        [('gradient', [0.5, 0.5]), ('gradient_readout', [1.0, 2.0])]
        >>> [(k, v.tolist()) for k, v in got.items()][2:]
        [('gradient_reversed', [-0.5, -0.5]), ('gradient_half', [1.0, -1.0])]
    """
    return {
        "gradient": grads.next_positive,
        "gradient_readout": (grads.readout_positive + grads.readout_negative) / 2,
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


def small_step(name: str, got: dict[str, Measured], labels: torch.Tensor) -> SmallStep:
    """Turn one direction's small-size readouts into shares of the clean gap.

    Args:
        name: The direction's name, as in ``got``'s keys ``<name>:raise_small``.
        got: The output of :func:`readout_scores`.
        labels: The held-out tokens' labels.

    Returns:
        The direction's effect at the small size.

    Examples:
        >>> t = torch.tensor
        >>> lp = t([-1.0, -1.0])
        >>> got = {"clean": Measured(t([2.0, 0.0]), 0.0, lp)}
        >>> got["pole:raise_small"] = Measured(t([2.0, 0.5]), 0.01, t([-1.0, -0.5]))
        >>> got["pole:lower_small"] = Measured(t([1.0, 0.0]), 0.02, lp)
        >>> s = small_step("pole", got, t([True, False]))
        >>> s.raise_shift, s.lower_shift, s.raise_kl, s.lower_kl
        (0.25, 0.5, 0.01, 0.02)
        >>> s.raise_next
        NextTokenShift(positive=0.0, negative=0.5)
    """
    clean = got["clean"]
    raised, lowered = got[f"{name}:raise_small"], got[f"{name}:lower_small"]
    gap = float(clean.scores[labels].mean() - clean.scores[~labels].mean())
    return SmallStep(
        raise_shift=float(raised.scores[~labels].mean() - clean.scores[~labels].mean()) / gap,
        lower_shift=float(clean.scores[labels].mean() - lowered.scores[labels].mean()) / gap,
        raise_kl=raised.kl,
        lower_kl=lowered.kl,
        raise_next=next_token_shift(clean.next_logp, raised.next_logp, labels),
        lower_next=next_token_shift(clean.next_logp, lowered.next_logp, labels),
    )


def causal_tests(
    runner: NeuronHookRunner,
    layer: int,
    directions: dict[str, torch.Tensor],
    train: tuple[Sequence[Window], Sequence[Sequence[int]], torch.Tensor],
    test: tuple[Sequence[Window], Sequence[Sequence[int]], torch.Tensor],
    size: float,
) -> CausalTests:
    """Steer and project each residual direction at ``layer``, read at the last block.

    The readout is the mass-mean direction of the last block's output on the clean
    training tokens. The gradient directions of :func:`gradient_directions` are added after
    the directions that are not random (a name with no ":"). Those directions are also
    raised and lowered at ``SMALL_STEP_SHARE`` of ``size``.

    Args:
        runner: The model.
        layer: The pole's layer: the block whose output each edit changes.
        directions: The directions by name. "mass_mean" must be one of them.
        train: The training (windows, kept positions, labels), to fit the readout and to
            take the gradients on.
        test: The held-out (windows, kept positions, labels), to measure on.
        size: The norm that every steering edit adds or subtracts.

    Returns:
        The readout and each direction's effect.
    """
    last = runner.n_layers - 1
    readout = mass_mean(collect(runner, train[0], train[1], last).residual, train[2])
    grads = outcome_gradients(runner, layer, train[0], train[1], readout)
    named = {k: v for k, v in directions.items() if ":" not in k}
    named |= gradient_directions(grads)
    units = {k: v / v.norm() for k, v in (named | directions).items()}
    small = size * SMALL_STEP_SHARE
    variants = {
        f"{name}:{kind}": fn
        for name, unit in units.items()
        for kind, fn in edits(unit, size).items()
    }
    for name in named:
        fns = edits(units[name], small)
        variants |= {f"{name}:raise_small": fns["raise"], f"{name}:lower_small": fns["lower"]}
    got = readout_scores(runner, test[0], test[1], layer, readout, variants)
    labels = test[2]
    clean = got["clean"].scores
    gap = float(clean[labels].mean() - clean[~labels].mean())
    effects = []
    for name, unit in units.items():
        effect = direction_effect(name, unit, units["mass_mean"], got, labels)
        extra = {
            "cosine_to_gradient": cosine(unit, units["gradient"]),
            "cosine_to_gradient_readout": cosine(unit, units["gradient_readout"]),
            "predicted": first_order(unit, grads, size, gap),
            "small": small_step(name, got, labels) if name in named else None,
        }
        effects.append(DirectionEffect.model_validate(effect.model_dump() | extra))
    return CausalTests(
        readout_layer=last,
        readout_auroc=auroc(clean, labels),
        size=size,
        small_size=small,
        directions=effects,
    )


def residual_tests(
    runner: NeuronHookRunner,
    layer: int,
    fitted: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    write: torch.Tensor,
    wins: tuple[Sequence[Window], Sequence[Window]],
    keeps: Sequence[Sequence[Sequence[int]]],
    sets: Sequence[TokenSet],
    n_random: int = RANDOM_DIRECTIONS,
) -> CausalTests:
    """Run :func:`causal_tests` on the residual probes, the pole's write and random directions.

    The random directions are the control. ``n_random`` are uniform on the sphere. The other
    ``n_random`` follow the covariance of the clean training activations at the layer.
    Every direction is added at one size: the norm of the mass-mean difference.

    Args:
        runner: The model.
        layer: The pole's layer.
        fitted: The residual site's (logistic weights, bias, mass-mean direction).
        write: The pole's signed output weights.
        wins: The (training, held-out) windows.
        keeps: The kept positions of each, as :func:`compare` chose them.
        sets: The (training, held-out) token sets, for their labels.
        n_random: How many random directions of each kind to add, with seeds 0 to
            ``n_random`` − 1.

    Returns:
        The tests of the mass-mean, logistic, pole and random directions.
    """
    w, _, d = fitted
    return causal_tests(
        runner,
        layer,
        {
            "mass_mean": d,
            "logistic": w,
            "pole": write,
            **random_directions(len(d), range(n_random)),
            **covariance_directions(sets[0].residual, range(n_random)),
        },
        (wins[0], keeps[0], sets[0].labels),
        (wins[1], keeps[1], sets[1].labels),
        size=float(d.norm()),
    )
