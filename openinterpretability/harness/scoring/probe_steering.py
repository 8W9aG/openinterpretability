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

from collections.abc import Sequence
from typing import NamedTuple

import torch

from openinterpretability.core.analysis.probing import (
    RANDOM_DIRECTIONS,
    SMALL_STEP_SHARE,
    CausalTests,
    DirectionEffect,
    NextTokenShift,
    SmallStep,
)
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.scoring.probe_gradients import (
    Edit,
    _batches,
    _next_ids,
    _next_logp,
    _replace_output,
    first_order,
    gradient_directions,
    outcome_gradients,
)
from openinterpretability.harness.scoring.probing import (
    TokenSet,
    Window,
    auroc,
    collect,
    cosine,
    mass_mean,
)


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
        on_device = ids.to(runner.device)  # pragma: no mutate, equivalent on the CPU
        logits = runner.forward({"input_ids": on_device, "attention_mask": mask})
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
    # The gradient directions come after the named ones and before the random controls.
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
