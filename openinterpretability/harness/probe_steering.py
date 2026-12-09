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
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch

from openinterpretability.core.probing import (
    RANDOM_DIRECTIONS,
    CausalTests,
    DirectionEffect,
    NextTokenShift,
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
    pad = runner.tokenizer.pad_token_id or 0
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        width = max(len(w.ids) for w, _ in batch)
        ids = torch.tensor([w.ids + [pad] * (width - len(w.ids)) for w, _ in batch])
        mask = torch.tensor([[1] * len(w.ids) + [0] * (width - len(w.ids)) for w, _ in batch])
        # The kept tokens in collect()'s order, so the scores line up with its labels.
        rows = [r for r, (_, k) in enumerate(batch) for _ in k]
        cols = [i for _, k in batch for i in k]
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
    training tokens.

    Args:
        runner: The model.
        layer: The pole's layer: the block whose output each edit changes.
        directions: The directions by name. "mass_mean" must be one of them.
        train: The training (windows, kept positions, labels), to fit the readout.
        test: The held-out (windows, kept positions, labels), to measure on.
        size: The norm that every steering edit adds or subtracts.

    Returns:
        The readout and each direction's effect.
    """
    last = runner.n_layers - 1
    readout = mass_mean(collect(runner, train[0], train[1], last).residual, train[2])
    units = {k: v / v.norm() for k, v in directions.items()}
    variants = {
        f"{name}:{kind}": fn
        for name, unit in units.items()
        for kind, fn in edits(unit, size).items()
    }
    got = readout_scores(runner, test[0], test[1], layer, readout, variants)
    labels = test[2]
    return CausalTests(
        readout_layer=last,
        readout_auroc=auroc(got["clean"].scores, labels),
        size=size,
        directions=[
            direction_effect(name, unit, units["mass_mean"], got, labels)
            for name, unit in units.items()
        ],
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

    The random directions are the control: ``n_random`` drawn uniformly on the sphere and
    ``n_random`` drawn from the covariance of the clean training activations at the layer.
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
