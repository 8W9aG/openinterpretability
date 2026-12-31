"""Leave default-on poles out of the ``explain-family`` joint plan (#13006).

The audit scan stops on a pole that is active on ``ReviewPolicy().max_active_share`` of its
tokens or more (``evidence.check_default_on``, outcome ``default_on``). Such a pole can never
be VERIFIED. If the joint plan picks it, the plan counts on a gain that never comes. Each
prompt that needs the pole then stays below the target until a re-plan.

So before the plan picks, :func:`leave_out_default_on` removes each candidate pole that is
default-on. A pole with an audit record is judged by its record
(``planner_helpers._default_on``). For a pole with no record, :func:`pole_shares` measures
the active share on the corpus sample of ``explain.unit_means``. The scan stays the
authority: this only stops the plan from counting on a pole that the scan will stop.
"""

from __future__ import annotations

from collections.abc import Sequence

import click

BATCH = 32  # windows in each forward pass of the measure
BINS = 30  # the bins of harness.hook_helpers.activation_histogram
SHOWN = 10  # poles that the plan log names; most negative poles are default-on


def active_share(values: Sequence[float]) -> float:
    """The share of ``values`` at or above the activation line, as ``check_default_on`` reads it.

    The line is ``activation_threshold`` times the largest value. A pole that is never
    active has the share 0: the scan stops on it as dead, not as default-on.

    Args:
        values: The pole's strength on each token (``pole_strength``, so never negative).

    Returns:
        The share, from 0 to 1.

    Examples:
        >>> active_share([0.0, 0.0, 0.0])
        0.0
        >>> active_share([1.0, 1.0, 1.0, 0.0])
        0.75
    """
    from openinterpretability.core.schemas import ReviewPolicy
    from openinterpretability.harness.hooks import activation_histogram

    scale = max(values, default=0.0)
    if scale <= 0:
        return 0.0
    line = ReviewPolicy().activation_threshold * scale
    return activation_histogram(values).share_at_least(line)


def column_shares(strength) -> list[float]:
    """Each column's :func:`active_share`, for all the columns at once.

    The share counts the values in the bins whose lower edge is at or above the line. It
    uses the 30 bins of ``activation_histogram``, as ``Histogram.share_at_least`` does.

    Args:
        strength: A ``(tokens, poles)`` tensor of pole strengths, never negative.

    Returns:
        Each column's share, from 0 to 1.

    Examples:
        >>> import torch
        >>> column_shares(torch.tensor([[10.0, 0.0], [3.0, 0.0], [2.0, 0.0], [0.0, 0.0]]))
        [0.5, 0.0]
    """
    import torch

    from openinterpretability.core.schemas import ReviewPolicy

    if strength.shape[0] == 0:
        return [0.0] * strength.shape[1]
    low, high = strength.min(0).values, strength.max(0).values
    width = (high - low) / BINS
    # The first bin whose lower edge is at or above the line. The line is at most the
    # largest value, so this bin exists.
    first = torch.ceil((ReviewPolicy().activation_threshold * high - low) / width)
    share = (strength >= low + first * width).float().mean(0)
    # A column of one value has no width, and all of it is at or above the line.
    share = torch.where(width > 0, share, torch.ones_like(share))
    return torch.where(high > 0, share, torch.zeros_like(share)).tolist()


def pole_shares(runner, texts: Sequence[str], units: Sequence, tokens: int) -> dict:
    """Each neuron pole's active share on the first ``tokens`` tokens of ``texts``.

    The sample is the one of ``explain.unit_means``: windows of ``explain.WINDOW`` tokens,
    each without its first token. Each pass captures only the layers of ``units``, and the
    shares of each layer's poles come from one tensor (:func:`column_shares`).

    Args:
        runner: The model's hook runner.
        texts: The corpus texts.
        units: The ``(layer, neuron, pole)`` keys to measure.
        tokens: How many tokens of the corpus to read.

    Returns:
        Each unit's share (:func:`active_share`).

    Examples:
        >>> import torch
        >>> from types import SimpleNamespace as N
        >>> acts = torch.tensor([[0.0, 1.0], [-1.0, 1.0], [-1.0, -0.1]] * 43).reshape(1, 129, 2)
        >>> runner = N(tokenizer=N(encode=lambda t: list(range(129))),
        ...            layer_activations=lambda ids, layers: {0: acts[:, : ids.shape[1]]})
        >>> pole_shares(runner, ["text"], [(0, 0, "negative"), (0, 1, "positive")], 128)
        {(0, 0, 'negative'): 0.66..., (0, 1, 'positive'): 0.66...}
    """
    import torch

    from openinterpretability.explain import WINDOW
    from openinterpretability.harness.hook_helpers import pole_strength
    from openinterpretability.scans.sweep import windows as sample_windows

    # Group the poles by layer: one tensor per layer gives all its shares at once.
    by_layer: dict = {}
    for unit in units:
        by_layer.setdefault(unit[0], []).append(unit)
    windows = sample_windows(runner, list(texts), tokens, WINDOW)
    if not windows:  # too few tokens for one window: no pole is active
        return {unit: 0.0 for unit in units}
    parts: dict = {layer: [] for layer in by_layer}
    for start in range(0, len(windows), BATCH):
        acts = runner.layer_activations(
            torch.tensor(windows[start : start + BATCH]), sorted(by_layer)
        )
        for layer, poles in by_layer.items():
            columns = acts[layer][:, 1:, [neuron for _, neuron, _ in poles]].float()
            parts[layer].append(columns.reshape(-1, len(poles)))
    out: dict = {}
    for layer, poles in by_layer.items():
        acts = torch.cat(parts[layer])
        strength = torch.stack(
            [pole_strength(acts[:, k], pole) for k, (_, _, pole) in enumerate(poles)], dim=1
        )
        shares = column_shares(strength)
        out.update({pole: shares[k] for k, pole in enumerate(poles)})
    return out


def default_on_poles(plans, states: dict, model: str, measure) -> dict:
    """The candidate poles of ``plans`` that are default-on, each with its active share.

    Heads are left as they are: the scan never stops on a head as default-on.

    Args:
        plans: Each prompt's plan (``explain_plan.plan``).
        states: The registry's states, by slug (``planner.load_states``).
        model: The model.
        measure: Gives the shares of a list of unrecorded poles (:func:`pole_shares`).

    Returns:
        Each default-on target, with its share. The share is None when a record decides
        and its scan has no histogram.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> poles = [N(target="L0/N1-", entity="pole", units=[(0, 1, "negative")]),
        ...          N(target="L0/H2", entity="head", units=[(0, 2, "head")])]
        >>> default_on_poles([N(experiments=poles)], {}, "m", lambda units: {units[0]: 0.8})
        {'L0/N1-': 0.8}
    """
    from openinterpretability.core.schemas import ReviewPolicy, scan_active_share
    from openinterpretability.explain import _slug
    from openinterpretability.planning.planner_helpers import _default_on

    policy, out, unrecorded, seen = ReviewPolicy(), {}, {}, set()
    for e in (e for planned in plans for e in planned.experiments):
        if e.entity != "pole" or e.target in seen:
            continue
        seen.add(e.target)
        state = states.get(_slug(model, e.units[0]))
        if state is None:
            unrecorded[e.units[0]] = e.target
        elif _default_on(state.record):
            out[e.target] = scan_active_share(state.record.submission, policy)
    shares = measure(list(unrecorded)) if unrecorded else {}
    for unit, share in shares.items():
        if share >= policy.max_active_share:
            out[unrecorded[unit]] = share
    return out


def drop(planned, left_out: dict) -> None:
    """Move the experiments of ``left_out`` from ``planned``'s experiments to its blocked units.

    Args:
        planned: One prompt's plan (``explain_plan.Plan``), changed in place.
        left_out: The default-on targets, with their shares (:func:`default_on_poles`).

    Examples:
        >>> from types import SimpleNamespace as N
        >>> on, off = N(target="L0/N1-", share=0.25), N(target="L0/N2+", share=0.5)
        >>> p = N(experiments=[on, off], blocked_units=[], planned_share=0.75, blocked=0.0)
        >>> drop(p, {"L0/N1-": 0.8})
        >>> [e.target for e in p.experiments], p.planned_share, p.blocked
        (['L0/N2+'], 0.5, 0.25)
        >>> p.blocked_units[0]["reason"]
        'default-on: the scan would stop on it'
    """
    gone = [e for e in planned.experiments if e.target in left_out]
    # One pass: a plan has thousands of candidates, and list.remove would scan for each.
    planned.experiments = [e for e in planned.experiments if e.target not in left_out]
    for e in gone:
        planned.planned_share -= e.share
        planned.blocked += e.share
        why = "default-on: the scan would stop on it"
        planned.blocked_units.append({"target": e.target, "share": e.share, "reason": why})


def leave_out_default_on(founds, runner, texts, tokens: int, states: dict, model: str) -> dict:
    """Remove the default-on candidate poles from each prompt's plan, and say which.

    Args:
        founds: Each prompt's analysis (``explain_family.analyse_family``), changed in place.
        runner: The model's hook runner.
        texts: The corpus texts of the unit means.
        tokens: How many tokens of ``texts`` the unit means read (``--mean-tokens``).
        states: The registry's states, by slug (``planner.load_states``).
        model: The model.

    Returns:
        The targets left out, with their shares (:func:`default_on_poles`).

    Examples:
        >>> from types import SimpleNamespace as N
        >>> head = N(target="L0/H2", entity="head", units=[(0, 2, "head")])
        >>> leave_out_default_on([N(planned=N(experiments=[head]))], None, [], 0, {}, "m")
        {}
    """
    plans = [found.planned for found in founds]
    left_out = default_on_poles(
        plans, states, model, lambda units: pole_shares(runner, texts, units, tokens)
    )
    if not left_out:
        return left_out
    for planned in plans:
        drop(planned, left_out)
    each = ", ".join(
        f"{target} ({'its record' if share is None else f'{share:.0%}'})"
        for target, share in list(left_out.items())[:SHOWN]
    )
    more = f", and {len(left_out) - SHOWN} more" if len(left_out) > SHOWN else ""
    click.echo(f"Left out {len(left_out)} default-on poles from the joint plan: {each}{more}.")
    return left_out
