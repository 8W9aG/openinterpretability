"""Causal scrubbing of one neuron pole, with the explanation as the labeller (#3210).

Causal scrubbing (Chan et al., 2022) tests whether an explanation captures what the
later layers use. The labels come from the detection judge, which read only the
explanation. Each held-out detection window is a target. Its *site* is its peak token.
The pole's value at the site is replaced in three ways, in one batched forward pass:

* ``same``: the site value of another window that the judge labelled the same.
* ``different``: the site value of a window that the judge labelled differently.
* ``simulated``: the mean site value of the windows in the target's label. This is
  Gao's (2026) variant with a window-level labeller. The explanation predicts a value,
  and that value goes in place of the real one.

The effect is KL(unpatched ‖ patched) of the next-token distribution, averaged over the
site and every position after it. If the explanation captures what the later layers
use, ``same`` and ``simulated`` are small and ``different`` is large.

The result is a diagnostic. It does not change a verdict (docs/PROTOCOL.md §4).
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import torch

from openinterpretability.core.analysis.explanation import CausalScrub, ScoredWindow
from openinterpretability.harness.hooks import NeuronHookRunner, replace_pole
from openinterpretability.harness.units import NeuronUnit, Unit

# The rows of the batch that scrubs one target window, after the unpatched row 0.
SOURCES = ("same", "different", "simulated")
# Significant digits kept on each KL, so tiny KLs (< 1e-4) keep ratio precision (#15505).
SIG_DIGITS = 6


def _round_kl(value: float) -> float:
    """Round a non-negative KL to :data:`SIG_DIGITS` significant digits.

    Args:
        value: A non-negative KL.

    Returns:
        ``value`` rounded to six significant digits.

    >>> _round_kl(0.0)
    0.0
    >>> _round_kl(1.2345678e-5)
    1.23457e-05
    """
    return float(f"{value:.{SIG_DIGITS}g}")


def site(window: ScoredWindow, skip_first: bool) -> int | None:
    """Find the site of a window: the index of its peak token.

    Args:
        window: A measured held-out window.
        skip_first: True for a unit with a first-token floor, which is not measured at
            the first token.

    Returns:
        The index of the peak token, or ``None`` when no token is measured.

    >>> w = ScoredWindow(text="ab", tokens=["a", "b"], activations=[3.0, 1.0], label=True)
    >>> site(w, skip_first=False), site(w, skip_first=True)
    (0, 1)
    """
    start = int(skip_first)
    values = window.activations[start:]
    if not values:
        return None
    return start + max(range(len(values)), key=values.__getitem__)


def downstream_kl(patched: torch.Tensor, unpatched: torch.Tensor, start: int) -> float:
    """Find the mean KL(unpatched ‖ patched) of the next-token distributions.

    Args:
        patched: The logits of the patched row, ``[seq, vocab]``.
        unpatched: The logits of the unpatched row, ``[seq, vocab]``.
        start: The first position to count: the site.

    Returns:
        The mean KL over the positions from ``start`` on. It is never below 0.

    >>> logits = torch.zeros(2, 3)
    >>> downstream_kl(logits, logits, 0)
    0.0
    """
    p = torch.log_softmax(unpatched[start:].float(), dim=-1)
    q = torch.log_softmax(patched[start:].float(), dim=-1)
    return max(0.0, float((p.exp() * (p - q)).sum(-1).mean()))


def _signed(strength: float, pole: str) -> float:
    """Find the raw activation whose ``pole`` component has a given strength.

    Args:
        strength: A pole strength, which is never negative.
        pole: ``"positive"`` or ``"negative"``.

    Returns:
        The strength for the positive pole, and the negated strength for the negative pole.
    """
    return strength if pole == "positive" else -strength


def _simulated_values(
    windows: Sequence[ScoredWindow],
    judged: list[tuple[int, ScoredWindow, int]],
    groups: dict[bool, list[tuple[int, ScoredWindow, int]]],
    simulated: Sequence[Sequence[float]] | None,
) -> tuple[str, dict[int, float]]:
    """Find the simulated pole strength at each judged window's site.

    Args:
        windows: All detection windows passed to :func:`causal_scrub`.
        judged: The ``(index, window, site)`` triples of judged windows.
        groups: ``judged`` grouped by the judge's boolean answer.
        simulated: Optional per-window, per-token predictions, or ``None`` for label means.

    Returns:
        ``(labeller, by_index)``, where ``by_index[i]`` is the simulated strength at window
        ``i``'s site.

    Raises:
        ValueError: ``simulated`` does not match ``windows``, or a site is out of range.
    """
    if simulated is None:
        mean = {
            label: sum(w.activations[s] for _, w, s in group) / len(group)
            for label, group in groups.items()
        }
        return "detection", {i: mean[bool(w.judged)] for i, w, _ in judged}
    if len(simulated) != len(windows):
        raise ValueError(f"simulated has {len(simulated)} windows; expected {len(windows)}")
    by_index: dict[int, float] = {}
    for i, _, at in judged:
        if at >= len(simulated[i]):
            raise ValueError(f"window {i} site {at} exceeds simulated length {len(simulated[i])}")
        by_index[i] = max(0.0, float(simulated[i][at]))
    return "token_simulation", by_index


@torch.no_grad()
def causal_scrub(
    runner: NeuronHookRunner,
    unit: Unit,
    windows: Sequence[ScoredWindow],
    seed: int,
    simulated: Sequence[Sequence[float]] | None = None,
) -> CausalScrub | None:
    """Scrub the pole on each judged detection window.

    Args:
        runner: The hook runner of the unit's model.
        unit: The unit. Only a :class:`NeuronUnit` can be scrubbed.
        windows: The detection windows, measured, with the judge's answers.
        seed: The seed that draws the same-label and other-label sources.
        simulated: Optional per-window, per-token predicted pole strengths from a
            token-level simulator (#15505). When given, ``simulated[i][at]`` replaces
            the label mean at target window ``i`` and site ``at``.

    Returns:
        The mean KL of each source over the targets. ``None`` for a unit that is not an
        MLP neuron pole. ``None`` when the judge put every window in one label, because
        then no window has a source with the other label.
    """
    if not isinstance(unit, NeuronUnit):
        return None
    judged, groups = _sites(windows, unit.skip_first)
    if not groups[True] or not groups[False]:
        return None
    labeller, sim_by_index = _simulated_values(windows, judged, groups, simulated)
    rng = random.Random(seed)  # the score's seed, so a rerun draws the same sources
    kls: dict[str, list[float]] = {name: [] for name in SOURCES}
    for n, (i, window, at) in enumerate(judged):
        label = bool(window.judged)
        same = [ws for m, ws in enumerate(judged) if m != n and bool(ws[1].judged) == label]
        if not same:  # no other window of this label to take the value from
            continue
        values = {
            "same": _strength(rng.choice(same)),
            "different": _strength(rng.choice(groups[not label])),
            "simulated": sim_by_index[i],
        }
        for name, kl in _scrub_one(runner, unit, window.text, at, values).items():
            kls[name].append(kl)
    targets = len(kls["same"])
    if not targets:
        return None
    return CausalScrub(
        labeller=labeller,
        targets=targets,
        judged_active=len(groups[True]),
        judged_inactive=len(groups[False]),
        **{f"{name}_kl": _round_kl(sum(v) / targets) for name, v in kls.items()},
    )


def _sites(
    windows: Sequence[ScoredWindow], skip_first: bool
) -> tuple[
    list[tuple[int, ScoredWindow, int]],
    dict[bool, list[tuple[int, ScoredWindow, int]]],
]:
    """Pair each judged window with its index and site, and group them by label.

    Args:
        windows: The detection windows, measured, with the judge's answers.
        skip_first: True for a unit with a first-token floor.

    Returns:
        The (index, window, site) triples, and the same triples keyed by the judge's answer.
    """
    judged = [
        (i, w, s)
        for i, w in enumerate(windows)
        if w.judged is not None and (s := site(w, skip_first)) is not None
    ]
    groups: dict[bool, list[tuple[int, ScoredWindow, int]]] = {True: [], False: []}
    for entry in judged:
        groups[bool(entry[1].judged)].append(entry)
    return judged, groups


def _strength(window_site: tuple[int, ScoredWindow, int]) -> float:
    """Find the pole strength of a window at its site.

    Args:
        window_site: An (index, window, site) triple.

    Returns:
        The measured strength at the site.
    """
    _, window, at = window_site
    return window.activations[at]


def _scrub_one(
    runner: NeuronHookRunner, unit: NeuronUnit, text: str, at: int, values: dict[str, float]
) -> dict[str, float]:
    """Scrub one target window, with each source in its own row of one batch.

    Args:
        runner: The hook runner of the unit's model.
        unit: The neuron pole.
        text: The target window's text.
        at: The target window's site.
        values: The pole strength to put at the site, for each name in ``SOURCES``.

    Returns:
        The KL of each patched row against the unpatched row 0, for each source.
    """
    ident = unit.ident
    encoded = runner.encode(text)
    rows = 1 + len(SOURCES)  # row 0 is the unpatched reference for every KL
    batch = {k: v.repeat(rows, *[1] * (v.dim() - 1)) for k, v in encoded.items()}

    def inject(act: torch.Tensor) -> torch.Tensor:
        """Put each source's value at the site, one row each.

        Args:
            act: The layer's MLP activations, ``[rows, seq, d_mlp]``.

        Returns:
            A patched copy. Row 0 stays unpatched.
        """
        act = act.clone()
        idx, pole = ident.neuron_idx, ident.pole
        for row, name in enumerate(SOURCES, start=1):
            source = torch.full_like(act[row, at, idx], _signed(values[name], pole))
            act[row, at, idx] = replace_pole(act[row, at, idx], source, pole)
        return act

    logits = runner.run_with_interventions(batch, {ident.layer: inject})
    return {
        name: downstream_kl(logits[row], logits[0], at) for row, name in enumerate(SOURCES, start=1)
    }
