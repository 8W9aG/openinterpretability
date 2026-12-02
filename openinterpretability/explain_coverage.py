"""Prompt coverage: how much of one answer the explained units bring back (issue #3742).

The registry's model coverage (:mod:`openinterpretability.coverage`) is the share of a
layer's loss rise that the VERIFIED poles bring back. Prompt coverage has the same form,
on the answer to one prompt:

    coverage = (kept − ablated) / (clean − ablated)

Each term is the answer's log-probability at its position. *clean* is the model as it is.
*ablated* mean-ablates every neuron pole and every attention head, past the first token.
*kept* does the same, except that the explained units keep their real values. A unit is
explained when it is VERIFIED, or in a VERIFIED superposition or circuit
(:func:`openinterpretability.explain._ranked`).

The same number of units, drawn at random, gives a baseline. It is the mean over a few
draws. Explained units that bring back no more than random ones explain no more of this
answer than any units would. The measure is causal, not first-order, so the long tail of
small attributions doesn't inflate it. It is reported, not gated.

The credited coverage is capped at 1 (#4507). On some prompts, mean-ablating the other
units raises the answer above the clean model, because they held it down. Then *kept*
exceeds *clean* and the raw ratio exceeds 1: 536% on one Pythia-70m prompt. The units still
bring the whole answer back, so they get full credit, and no more. The raw value is kept
and reported as an overshoot, so that a reader sees it.

:func:`add_gains` measures how much coverage each planned experiment would add, if its
units were explained too. That ranks the experiments by what they would explain of this
answer, not by first-order attribution. Each gain costs one forward pass, so it is measured
for a pool of the top planned experiments and for every superposition and circuit.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable

import torch
from labinacan.progress import Progress

from openinterpretability.explain_groups import HEAD

DRAWS = 4  # random sets for the baseline
SEED = 0  # their seed, which a record stores (#4793)


def _neuron_keep_hook(mean: torch.Tensor, layer_poles: list[tuple[int, str]]):
    """Mean-ablate a layer's neurons past token 0 except the kept ``layer_poles``.

    Args:
        mean: Layer mean activation tensor.
        layer_poles: ``(index, pole)`` pairs to keep active.

    Returns:
        Forward hook callable.
    """
    pos_idx = [n for n, pole in layer_poles if pole == "positive"]
    neg_idx = [n for n, pole in layer_poles if pole != "positive"]

    def intervene(act: torch.Tensor) -> torch.Tensor:
        """Keep the active side of each listed pole, replacing everything else with the mean.

        Args:
            act: Layer neuron activation tensor.

        Returns:
            Intervened activation tensor.
        """
        out = mean.to(act).expand_as(act).clone()
        if pos_idx:
            a = act[..., pos_idx]
            out[..., pos_idx] = torch.where(a > 0, a, out[..., pos_idx])
        if neg_idx:
            a = act[..., neg_idx]
            out[..., neg_idx] = torch.where(a < 0, a, out[..., neg_idx])
        out[..., 0, :] = act[..., 0, :]  # the first token stays, as in the attribution
        return out

    return intervene


def keep_hooks(runner, means, keep: Iterable[tuple[int, int, str]]):
    """``(neuron hooks, head hooks)`` that mean-ablate every unit but ``keep``, past token 0."""
    poles: dict[int, list[tuple[int, str]]] = {}
    heads: dict[int, set[int]] = {}
    # Partition kept units by layer so each layer hook inspects only its own poles and heads.
    for layer, index, pole in keep:
        if pole == HEAD:
            heads.setdefault(layer, set()).add(index)
        else:
            poles.setdefault(layer, []).append((index, pole))

    def heads_at(layer: int):
        def intervene(z: torch.Tensor) -> torch.Tensor:
            z, d = z.clone(), runner.head_dim(layer)
            mean = means.heads[layer].to(z)
            for h in range(runner.n_heads):
                if h not in heads.get(layer, set()):
                    cols = slice(h * d, (h + 1) * d)
                    z[..., 1:, cols] = mean[cols]
            return z

        return intervene

    layers = range(runner.n_layers)
    return {la: _neuron_keep_hook(means.neurons[la], poles.get(la, [])) for la in layers}, (
        {la: heads_at(la) for la in layers} if means.heads else {}
    )


@torch.no_grad()
def _log_prob(runner, prompt: str, token: int, position: int, hooks=None) -> float:
    neurons, heads = hooks or ({}, {})
    with runner.hooks(neurons, None, heads):
        logits = runner.forward(runner.encode(prompt))[0, position].float()
    return float(torch.log_softmax(logits, -1)[token])


def _raw(clean: float, ablated: float, kept: float) -> float | None:
    """(kept − ablated) / (clean − ablated), or None when ablating changes nothing."""
    span = clean - ablated
    return (kept - ablated) / span if abs(span) > 1e-9 else None


def _share(clean: float, ablated: float, kept: float) -> float | None:
    """The credited coverage: :func:`_raw`, at most 1 (module docstring)."""
    raw = _raw(clean, ablated, kept)
    return None if raw is None else min(raw, 1.0)


def _coverage_dict(
    keep, runner, means, clean, ablated, kept, full, raw, baseline,
    *, heads_only=None, poles_only=None, minimal=(), minimal_coverage=None,
) -> dict:  # fmt: skip
    """Build the shared coverage summary dictionary for full and fast paths.

    Args:
        keep: Explained units kept active.
        runner: The model's runner.
        means: Each unit's corpus mean.
        clean: Clean answer log-probability.
        ablated: Mean-ablated answer log-probability.
        kept: Kept-set answer log-probability.
        full: Credited coverage, capped at 1, or None.
        raw: Uncapped coverage ratio, or None.
        baseline: Credited coverages of matched random draws.
        heads_only: Coverage keeping only heads, or None.
        poles_only: Coverage keeping only neuron poles, or None.
        minimal: Pruned minimal unit set.
        minimal_coverage: Coverage of ``minimal``, or None.

    Returns:
        Prompt coverage summary dictionary.
    """
    heads = [u for u in keep if u[2] == HEAD]
    return {
        "units": len(keep), "clean": clean, "ablated": ablated, "kept": kept,
        "coverage": full, "raw": raw,
        "overshoot": raw is not None and raw > 1.0,  # the kept units push past the clean run
        "random": sum(baseline) / len(baseline) if baseline else None,
        "random_draws": baseline,  # each draw's coverage, for the page's figure (#4479)
        "random_spread": _spread(baseline),
        "random_matched": True,
        "heads_only": heads_only, "poles_only": poles_only,
        "heads_kept": dict(sorted(Counter(u[0] for u in heads).items())),
        "n_heads": getattr(runner, "n_heads", None) if getattr(means, "heads", None) else None,
        "minimal_units": list(minimal),
        "minimal_coverage": minimal_coverage,
    }  # fmt: skip


def _fast_coverage(runner, prompt, means, token, position, order, draws: int, seed: int) -> dict:
    """Batched coverage and matched random baseline without minimal-set pruning (#7005).

    Args:
        runner: The model's runner.
        prompt: The prompt.
        means: Each unit's corpus mean.
        token: The answer token id.
        position: The answer position.
        order: ``Explanation.order`` tuples ``(unit, attribution, status, explained)``.
        draws: Number of matched random sets to score.
        seed: Random seed for :func:`matched_draw`.

    Returns:
        Coverage summary dictionary with ``coverage`` and ``random_draws`` populated.
    """
    keep = [unit for unit, _, _, explained in order if explained]
    rng, units = random.Random(seed), [unit for unit, *_ in order]
    random_sets = [matched_draw(rng, units, keep) for _ in range(draws if keep else 0)]
    sets = scorer(runner, means, prompt, token, position, [])
    raws = sets.raw([keep, *random_sets])
    raw = raws[0]
    full = None if raw is None else min(raw, 1.0)
    baseline = [min(r, 1.0) for r in raws[1:] if r is not None]
    kept = sets.ablated if raw is None else sets.ablated + raw * (sets.clean - sets.ablated)
    return _coverage_dict(keep, runner, means, sets.clean, sets.ablated, kept, full, raw, baseline)


def prompt_coverage(
    runner, prompt, means, token, position, order, *, draws=DRAWS, seed=SEED, minimal: bool = True
):
    """The explained units' coverage of the answer, and the random baseline (module docstring).

    ``order`` is ``Explanation.order``: every unit with its status and whether it is explained.
    The baseline draws, per layer, as many heads and as many neuron poles as the kept set
    holds (:func:`matched_draw`, #4777). When ``minimal`` is True, kept units are measured by
    kind and pruned (:func:`minimal_set`). Pass ``minimal=False`` to batch ``keep`` and random
    draws without pruning (#7005).
    """
    if not minimal:
        return _fast_coverage(runner, prompt, means, token, position, order, draws, seed)
    keep = [unit for unit, _, _, explained in order if explained]
    clean = _log_prob(runner, prompt, token, position)
    ablated = _log_prob(runner, prompt, token, position, keep_hooks(runner, means, []))

    def share(units) -> float | None:
        value = _log_prob(runner, prompt, token, position, keep_hooks(runner, means, units))
        return _share(clean, ablated, value)

    kept = _log_prob(runner, prompt, token, position, keep_hooks(runner, means, keep))
    rng, units = random.Random(seed), [unit for unit, *_ in order]
    progress, randoms = Progress("random sets measured", draws if keep else 0), []
    for _ in range(draws if keep else 0):
        randoms.append(share(matched_draw(rng, units, keep)))
        progress.step()
    baseline = [r for r in randoms if r is not None]
    raw = _raw(clean, ablated, kept)
    full = _share(clean, ablated, kept)
    heads = [u for u in keep if u[2] == HEAD]
    loo = (
        _leave_one_out(runner, means, prompt, token, position, keep)
        if keep and full is not None and full > 0 and runner is not None and means is not None
        else None
    )
    pruned = minimal_set(share, keep, full, leave_one_out=loo) if keep else []
    return _coverage_dict(
        keep, runner, means, clean, ablated, kept, full, raw, baseline,
        heads_only=share(heads) if keep else None,
        poles_only=share([u for u in keep if u[2] != HEAD]) if keep else None,
        minimal=pruned,
        minimal_coverage=share(pruned) if pruned else None,
    )  # fmt: skip


def _kind(unit) -> tuple[int, bool]:
    """A unit's layer, and whether it is a head: what a matched draw keeps the same."""
    return unit[0], unit[2] == HEAD


def matched_draw(rng: random.Random, units: list, keep: list) -> list:
    """Units drawn at random, with ``keep``'s number of heads and of poles in each layer.

    An unmatched draw from every unit is nearly all neuron poles. So it scores near 0 when
    the kept set holds many heads, whatever they explain (#4777).
    """
    pools: dict[tuple[int, bool], list] = {}
    for unit in sorted(units):  # not in attribution order, which a near tie can reorder
        pools.setdefault(_kind(unit), []).append(unit)
    drawn = []
    for kind, n in sorted(Counter(_kind(u) for u in keep).items()):
        pool = pools.get(kind, [])
        drawn += rng.sample(pool, min(n, len(pool)))
    return drawn


MINIMAL = 0.9  # the minimal set keeps at least this share of the kept set's coverage


def _leave_one_out(runner, means, prompt: str, token: int, position: int, keep: list) -> list:
    """Batched leave-one-out coverages for Pass 1 of :func:`minimal_set` (#7005).

    Args:
        runner: The model's runner.
        means: Each unit's corpus mean.
        prompt: The prompt.
        token: The answer token id.
        position: The answer position.
        keep: The kept units, one dropped per row.

    Returns:
        Credited coverage with ``keep[i]`` removed, in ``keep`` order.
    """
    sets = scorer(runner, means, prompt, token, position, [])
    base = sets.masks([keep])
    # Expand the single kept mask to len(keep) rows and clear one unit per row.
    masks = tuple(m.expand(-1, len(keep), -1).clone() for m in base)
    for row, (layer, index, pole) in enumerate(keep):
        target = masks[2] if pole == HEAD else masks[0] if pole == "positive" else masks[1]
        target[layer, row, index] = False
    return [None if v is None else min(v, 1.0) for v in sets.raw_masks(masks)]


def minimal_set(
    share, keep: list, full: float | None, keep_share: float = MINIMAL, *, leave_one_out=None
) -> list:
    """The smallest subset of ``keep`` found whose coverage stays >= ``keep_share`` × ``full``.

    It is greedy, in two passes. The first pass measures each unit's drop when it alone is
    removed (batched when ``leave_one_out`` is supplied). The second removes units in order
    of smallest drop, while the coverage holds. ``share(units)`` is the coverage of ``units``.

    Args:
        share: Callable returning the credited coverage for a subset of ``keep``.
        keep: The explained units to prune.
        full: The coverage of ``keep``.
        keep_share: Minimum fraction of ``full`` to retain.
        leave_one_out: Optional precomputed coverages with ``keep[i]`` removed.

    Returns:
        The pruned subset of ``keep``.
    """
    if full is None or full <= 0:
        return list(keep)
    floor = keep_share * full
    steps = len(keep) if leave_one_out is not None else 2 * len(keep)
    drops, progress = [], Progress("units tried for the minimal set", steps)
    # Pass 1: score each single-unit drop (reusing batched values when available).
    for i, unit in enumerate(keep):
        rest = share(keep[:i] + keep[i + 1 :]) if leave_one_out is None else leave_one_out[i]
        drops.append(((full - rest) if rest is not None else float("inf"), i, unit))
        if leave_one_out is None:
            progress.step()
    current = list(keep)
    for _, _, unit in sorted(drops, key=lambda d: (d[0], d[1])):
        trial = [u for u in current if u != unit]
        value = share(trial) if trial else None
        if value is not None and value >= floor:
            current = trial
        progress.step()
    return current


def _spread(values: list[float]) -> float | None:
    """The population standard deviation of ``values``, or None with fewer than two."""
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    return (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5


POOL = 40  # planned unit experiments whose gain is measured, in attribution order


def add_gains(runner, prompt, means, token, position, order, planned, *, pool=POOL):
    """Set ``gain`` on the first ``pool`` unit experiments and every group experiment.

    A gain is the coverage with the experiment's units kept too, minus the coverage now.
    The experiments with a gain are put first, highest gain first, in each list.
    """
    keep = [unit for unit, _, _, explained in order if explained]
    clean = _log_prob(runner, prompt, token, position)
    ablated = _log_prob(runner, prompt, token, position, keep_hooks(runner, means, []))
    now = _share(clean, ablated, _log_prob(runner, prompt, token, position,
                                           keep_hooks(runner, means, keep)))  # fmt: skip
    if now is None:
        return
    measured = [*planned.experiments[:pool], *planned.groups]
    progress = Progress("experiments measured for their gain", len(measured))
    for e in measured:
        hooks = keep_hooks(runner, means, [*keep, *e.units])
        after = _share(clean, ablated, _log_prob(runner, prompt, token, position, hooks))
        e.gain = None if after is None else after - now
        progress.step()

    def by_gain(e):
        return (e.gain is None, -(e.gain or 0.0))

    planned.experiments.sort(key=by_gain)  # stable: unmeasured ones keep attribution order
    planned.groups.sort(key=by_gain)


GREEDY_POOL = 256  # candidates rescored at each pick of the greedy plan (explain_joint.POOL)
GREEDY_STEPS = 400  # the most experiments the greedy plan picks


def scorer(runner, means, prompt: str, token: int, position: int, explained):
    """The batched coverage measure of one prompt, with ``explained`` kept (#7061).

    Args:
        runner: The model's runner.
        means: The unit means, the values of an ablated unit.
        prompt: The prompt.
        token: The answer's token id.
        position: The answer's position.
        explained: The units that every kept set keeps.

    Returns:
        A :class:`~openinterpretability.explain_batched.KeptSets` for the prompt.
    """
    from openinterpretability.explain_batched import KeptSets

    return KeptSets(runner, means, prompt, token, position, explained)


def coverage_plan(runner, prompt, means, token, position, order, planned, target: float,
                  *, pool: int = GREEDY_POOL, steps: int = GREEDY_STEPS) -> dict:  # fmt: skip
    """The fewest planned unit experiments that bring the coverage to ``target`` (#4476, #4558).

    The target is causal coverage, not a share of |attribution|. The plan is the lazy greedy
    plan of :func:`openinterpretability.explain_joint.greedy` over every planned unit
    experiment. Each pick's ``gain`` becomes its marginal gain. ``planned.experiments`` is
    reordered with the picks first, in pick order. ``picked`` is the coverage with the
    explained units and the picks kept. ``reach`` is the best coverage found: the picks', or
    with every planned unit kept, whichever is higher.
    """
    from openinterpretability.explain_joint import greedy

    explained = [unit for unit, _, _, done in order if done]
    sets = scorer(runner, means, prompt, token, position, explained)
    every = sets.raw([[u for e in planned.experiments for u in e.units]])[0]
    every = -1.0 if every is None else every
    found = greedy([sets], planned.experiments, target, pool=pool, steps=steps)
    for pick, gain in zip(found.chosen, found.gains, strict=True):
        pick.gain = gain
    rest = [e for e in planned.experiments if e not in found.chosen]
    planned.experiments[:] = found.chosen + rest
    (now,), (picked,) = found.now, found.picked
    out = {"target": target, "now": now, "picked": picked,
           "reach": max(picked, min(every, 1.0)), "overshoot": every > 1.0,
           "chosen": [e.target for e in found.chosen]}  # fmt: skip
    return out | {"experiments": len(found.chosen) if found.reached else None}
