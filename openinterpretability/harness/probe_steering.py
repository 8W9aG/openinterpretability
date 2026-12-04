"""Steering and projection tests of a concept's residual directions, read downstream.

Representation Engineering (Zou et al., 2023, section 5.1) found that the direction
that best predicts a concept can change behaviour least. Correlation alone can't rank
directions, so this module runs two of its tests on each direction at the pole's layer:

* *termination*: project the direction out of the residual stream at every position;
* *manipulation*: add it to, or subtract it from, the stream at every position.

The concept's measure is a readout downstream: the mass-mean direction of the last
block's output, fitted on the clean training tokens. The next-token KL from the clean
run shows how much each edit changes the model's output as a whole.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from openinterpretability.core.probing import CausalTests, DirectionEffect
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.probe_scores import auroc
from openinterpretability.harness.probing import (
    TokenSet,
    Window,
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


def _readout_run(runner: NeuronHookRunner, layer: int, ids, mask, fn: Edit | None):
    """Run the model with ``fn`` on ``layer``'s output.

    Args:
        runner: The model.
        layer: The block whose output ``fn`` edits.
        ids: The token ids, ``[batch, seq]``.
        mask: The attention mask, ``[batch, seq]``.
        fn: The edit, or None for a clean run.

    Returns:
        The last block's output and the logits, both as float32 on the CPU.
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
        seen["last"] = out.detach().float().cpu()

    handles = []
    if fn is not None:  # registered first, so the recorder sees the edit at the last block
        handles.append(runner.layers[layer].register_forward_hook(_replace_output(fn)))
    handles.append(runner.layers[runner.n_layers - 1].register_forward_hook(record))
    try:
        logits = runner.forward({"input_ids": ids.to(runner.device), "attention_mask": mask})
    finally:
        for handle in handles:
            handle.remove()
    return seen["last"], logits.detach().float().cpu()


@torch.no_grad()
def readout_scores(
    runner: NeuronHookRunner,
    wins: Sequence[Window],
    keep: Sequence[Sequence[int]],
    layer: int,
    readout: torch.Tensor,
    variants: dict[str, Edit],
    batch_size: int = 8,
) -> dict[str, tuple[torch.Tensor, float]]:
    """Return the readout at the kept positions under each edit, with its mean KL.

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
        For "clean" and each edit's name: the readout at each kept token, in
        :func:`collect`'s order, and the mean KL (0 for "clean").
    """
    scores: dict[str, list[torch.Tensor]] = {"clean": [], **{k: [] for k in variants}}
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
        last, logits = _readout_run(runner, layer, ids, mask, None)
        scores["clean"].append(last[rows, cols] @ readout)
        clean = logits[rows, cols].log_softmax(-1)
        for name, fn in variants.items():
            last, logits = _readout_run(runner, layer, ids, mask, fn)
            scores[name].append(last[rows, cols] @ readout)
            edited = logits[rows, cols].log_softmax(-1)
            # KL(clean ‖ edited); clamped, because rounding can make a near-zero KL negative.
            kl[name] += float((clean.exp() * (clean - edited)).sum(-1).clamp(min=0).sum())
    n = sum(len(k) for _, k in todo)
    return {name: (torch.cat(v), kl.get(name, 0.0) / n) for name, v in scores.items()}


def direction_effect(
    name: str,
    unit: torch.Tensor,
    mass_mean_unit: torch.Tensor,
    got: dict[str, tuple[torch.Tensor, float]],
    labels: torch.Tensor,
) -> DirectionEffect:
    """Turn one direction's readouts into shares of the clean gap.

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
        >>> got = {"clean": (t([2.0, 0.0]), 0.0), "pole:termination": (t([1.0, 0.0]), 0.1)}
        >>> got |= {"pole:raise": (t([3.0, 1.0]), 0.2), "pole:lower": (t([0.5, -1.0]), 0.3)}
        >>> e = direction_effect("pole", t([1.0, 0.0]), t([0.6, 0.8]), got, t([True, False]))
        >>> e.cosine_to_mass_mean
        0.6...
        >>> e.termination_gap, e.raise_shift, e.lower_shift, e.lower_kl
        (0.5, 0.5, 0.75, 0.3)
    """
    clean = got["clean"][0]
    gap = float(clean[labels].mean() - clean[~labels].mean())
    cut, raised, lowered = (got[f"{name}:{k}"][0] for k in ("termination", "raise", "lower"))
    return DirectionEffect(
        direction=name,
        cosine_to_mass_mean=cosine(unit, mass_mean_unit),
        termination_gap=float(cut[labels].mean() - cut[~labels].mean()) / gap,
        termination_auroc=auroc(cut, labels),
        raise_shift=float(raised[~labels].mean() - clean[~labels].mean()) / gap,
        lower_shift=float(clean[labels].mean() - lowered[labels].mean()) / gap,
        termination_kl=got[f"{name}:termination"][1],
        raise_kl=got[f"{name}:raise"][1],
        lower_kl=got[f"{name}:lower"][1],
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
        readout_auroc=auroc(got["clean"][0], labels),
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
) -> CausalTests:
    """Run :func:`causal_tests` on the residual probes ``fitted`` and the pole's ``write``.

    Every direction is added at one size: the norm of the mass-mean difference.

    Args:
        runner: The model.
        layer: The pole's layer.
        fitted: The residual site's (logistic weights, bias, mass-mean direction).
        write: The pole's signed output weights.
        wins: The (training, held-out) windows.
        keeps: The kept positions of each, as :func:`compare` chose them.
        sets: The (training, held-out) token sets, for their labels.

    Returns:
        The tests of the mass-mean, logistic and pole directions.
    """
    w, _, d = fitted
    return causal_tests(
        runner,
        layer,
        {"mass_mean": d, "logistic": w, "pole": write},
        (wins[0], keeps[0], sets[0].labels),
        (wins[1], keeps[1], sets[1].labels),
        size=float(d.norm()),
    )
