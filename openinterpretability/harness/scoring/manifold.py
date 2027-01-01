"""Measure the multi-dimensional feature check (``core.manifold.ManifoldCheck``).

The axes are the audited pole and its top partner poles. Each axis is divided by its
peak over every token of the top examples. So a partner with large activations doesn't
fill the first component. Unit variance would be worse: it would blow a partner that is
silent on a family, with tiny jitter, up into a full axis.

* **The activating set.** Each top example is run again, and the poles are read at the
  audited pole's peak.
* **The families.** Each word goes into every carrier sentence of
  :data:`openinterpretability.harness.scoring.specificity.CARRIERS`. A pole's strength on the word
  is its
  peak over the word's tokens, as a mean over the carriers.

A circle's score follows Engels et al. (2024). Their first component is often an
intensity direction and the circle lies in components 2 and 3. So the score takes the
better of the planes 1–2 and 2–3. The p-value repeats that choice on each shuffled
order, so it pays for the choice.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from openinterpretability.core.analysis.manifold import FamilyManifold, ManifoldCheck, ManifoldPole
from openinterpretability.core.schemas import (
    ACTIVATION_THRESHOLD,
    ActivatingExample,
    CorrelatedNeuron,
)
from openinterpretability.core.stats import spearman_columns
from openinterpretability.harness.hooks import NeuronHookRunner, pole_strength
from openinterpretability.harness.scoring.specificity import CARRIERS

PARTNERS = 5  # partner poles beside the audited pole
SHOWN = 3  # principal components whose explained variance is recorded
SHUFFLES = 999  # shuffled orders for each p-value
FAMILIES: dict[str, tuple[str, tuple[str, ...]]] = {
    "weekdays": ("circle", ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                            "Saturday", "Sunday")),
    "months": ("circle", ("January", "February", "March", "April", "May", "June", "July",
                          "August", "September", "October", "November", "December")),
    "numbers": ("line", ("one", "two", "three", "four", "five", "six", "seven", "eight",
                         "nine", "ten", "eleven", "twelve")),
}  # fmt: skip


def axes(neuron_idx: int, pole, partners: Sequence[CorrelatedNeuron]) -> list[ManifoldPole]:
    """The audited pole, then its top :data:`PARTNERS` partner poles.

    Args:
        neuron_idx: Index of the audited neuron in its layer.
        pole: Sign of the audited neuron's pole.
        partners: Top correlated partner neurons ordered by strength.

    Returns:
        List starting with the audited :class:`ManifoldPole` followed by up to :data:`PARTNERS`
        partner poles.

    Examples:
        >>> p = CorrelatedNeuron(
        ...     neuron_idx=7, pole="negative", coactivation_lift=2.0,
        ...     coactivation_lift_lower=1.5, coactive_tokens=10, spearman=0.8, pearson=0.8,
        ... )
        >>> [(a.neuron_idx, a.pole) for a in axes(3, "positive", [p])]
        [(3, 'positive'), (7, 'negative')]
    """
    own = ManifoldPole(neuron_idx=neuron_idx, pole=pole)
    return [own, *(ManifoldPole(neuron_idx=c.neuron_idx, pole=c.pole) for c in partners)][
        : 1 + PARTNERS
    ]


def _strengths(acts: torch.Tensor, poles: Sequence[ManifoldPole]) -> torch.Tensor:
    """``[seq, len(poles)]``: each pole's strength at each token, from layer ``acts``.

    Args:
        acts: MLP hidden activations ``[seq, width]`` for one text.
        poles: Poles to read from ``acts``.
    """
    columns = [pole_strength(acts[:, p.neuron_idx], p.pole) for p in poles]
    return torch.stack(columns, dim=1).float().cpu()


def _layer(runner: NeuronHookRunner, text: str, layer: int) -> torch.Tensor:
    """``[seq, width]``: the MLP hidden activations of ``layer`` on ``text``.

    Args:
        runner: Hook runner holding the model.
        text: Input prompt to run through the model.
        layer: Decoder layer index to read.
    """
    return runner.layer_activations(text, [layer])[layer][0]


def word_vector(runner, layer: int, poles, word: str) -> torch.Tensor | None:
    """Each pole's peak over ``word``'s tokens, as a mean over the carriers.

    ``None`` when no carrier measures a token of the word.

    Args:
        runner: Hook runner holding the model and tokenizer.
        layer: Decoder layer index to read.
        poles: Audited pole and its partner poles.
        word: Family member word inserted into each carrier sentence.

    Returns:
        Mean per-pole peak tensor ``[poles]`` over all carriers that span ``word``, or ``None``
        when no carrier aligns.

    Examples:
        >>> from types import SimpleNamespace
        >>> tok = lambda text, return_offsets_mapping=True: {"offset_mapping": [(0, len(text))]}
        >>> runner = SimpleNamespace(
        ...     tokenizer=tok,
        ...     layer_activations=lambda text, layers: {0: torch.tensor([[[2.0, -3.0]]])},
        ... )
        >>> poles = [ManifoldPole(neuron_idx=0, pole="positive")]
        >>> word_vector(runner, 0, poles, "Monday").tolist()
        [2.0]
    """
    found = []
    for carrier in CARRIERS:
        before, after = carrier.split("{}")
        text, start = f"{before}{word}{after}", len(before)
        offsets = runner.tokenizer(text, return_offsets_mapping=True)["offset_mapping"]
        values = _strengths(_layer(runner, text, layer), poles)
        held = [i for i, (a, b) in enumerate(offsets) if a < start + len(word) and b > start]
        if len(offsets) == len(values) and held:
            found.append(values[held].max(dim=0).values)
    return torch.stack(found).mean(dim=0) if found else None


def peak_vector(runner, layer: int, poles, example: ActivatingExample, skip_first: bool):
    """The poles at the audited pole's peak, and each pole's peak over the example.

    The example's text is run again.

    Args:
        runner: Hook runner holding the model.
        layer: Decoder layer index to read.
        poles: Audited pole first, followed by its partner poles.
        example: Top activating example whose text is re-run.
        skip_first: Skip position 0 when the example has more than one token.

    Returns:
        Tuple ``(at_peak, peaks)`` of pole strengths at the audited pole's peak and each pole's
        maximum over the example.

    Examples:
        >>> from types import SimpleNamespace
        >>> runner = SimpleNamespace(
        ...     layer_activations=lambda text, layers: {0: torch.tensor([[[1.0, 4.0], [3.0, 2.0]]])}
        ... )
        >>> poles = [
        ...     ManifoldPole(neuron_idx=0, pole="positive"),
        ...     ManifoldPole(neuron_idx=1, pole="positive"),
        ... ]
        >>> at_peak, peaks = peak_vector(runner, 0, poles, SimpleNamespace(text="a b"), False)
        >>> (at_peak.tolist(), peaks.tolist())
        ([3.0, 2.0], [3.0, 4.0])
    """
    values = _strengths(_layer(runner, example.text, layer), poles)
    start = int(skip_first and len(values) > 1)
    return values[start + int(values[start:, 0].argmax())], values[start:].max(dim=0).values


def scaled(rows: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """``rows`` with each pole divided by its scale; a pole with no scale is 0.

    Args:
        rows: Activation matrix ``[samples, poles]``.
        scales: Peak scale per pole ``[poles]``.

    Returns:
        Scaled activation matrix ``[samples, poles]`` with zero columns where ``scales <= 0``.

    Examples:
        >>> scaled(torch.tensor([[2.0, 3.0]]), torch.tensor([2.0, 0.0])).tolist()
        [[1.0, 0.0]]
    """
    return torch.where(scales > 0, rows / scales.clamp_min(1e-12), torch.zeros_like(rows))


def pca(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The coordinates, the variances and the unit components of the centred ``rows``.

    Args:
        rows: Activation matrix ``[samples, poles]`` to decompose.

    Returns:
        Tuple ``(coords, variances, components)`` from the SVD of mean-centred ``rows``.

    Examples:
        >>> _, variances, _ = pca(torch.tensor([[0.0, 0.0], [2.0, 0.0]]))
        >>> [round(float(v), 4) for v in variances]
        [2.0, 0.0]
    """
    z = rows.double() - rows.double().mean(dim=0)
    u, s, vt = torch.linalg.svd(z, full_matrices=False)
    return u * s, s**2, vt


def ratios(variances: torch.Tensor) -> list[float]:
    """The first :data:`SHOWN` shares of variance, or none when nothing varies.

    Args:
        variances: Squared singular values from :func:`pca`, largest first.

    Returns:
        Up to :data:`SHOWN` rounded variance fractions summing to 1, or an empty list if total is 0.

    Examples:
        >>> ratios(torch.tensor([3.0, 1.0]))
        [0.75, 0.25]
    """
    total = float(variances.sum())
    return [round(float(v) / total, 4) for v in variances[:SHOWN]] if total > 0 else []


def participation_ratio(variances: torch.Tensor) -> float:
    """``(Σλ)² / Σλ²``: the effective number of dimensions; 0 when nothing varies.

    Args:
        variances: Squared singular values from :func:`pca`.

    Returns:
        Effective dimensionality rounded to 4 decimals, or ``0.0`` when all variances are zero.

    Examples:
        >>> participation_ratio(torch.tensor([1.0, 1.0]))
        2.0
    """
    squares = float((variances**2).sum())
    return round(float(variances.sum()) ** 2 / squares, 4) if squares > 0 else 0.0


def circle_score(coords: torch.Tensor, places: torch.Tensor, n: int) -> torch.Tensor:
    """Mean resultant length for each column of ``places``.

    Args:
        coords: 2D plane coordinates ``[n, 2]``.
        places: Cycle indices ``[n, m]``, one ordering per column.
        n: Cycle length.

    Returns:
        Resultant length in ``[0, 1]`` for each column of ``places``.

    Examples:
        >>> coords = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
        >>> places = torch.tensor([[0], [1], [2], [3]])
        >>> round(float(circle_score(coords, places, 4)[0]), 4)
        1.0
    """
    angles = torch.atan2(coords[:, 1], coords[:, 0])[:, None]
    cycle = 2 * math.pi * places.double() / n
    forward = torch.exp(1j * (angles - cycle)).sum(dim=0).abs()
    backward = torch.exp(1j * (angles + cycle)).sum(dim=0).abs()
    return torch.maximum(forward, backward) / len(angles)


def _best(shape: str, coords: torch.Tensor, orders: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
    """The best score for each column of ``orders``, and column 0's components (1-based).

    On a tie the first components win. With no components every score is 0.

    Args:
        shape: Expected manifold geometry, ``"circle"`` or ``"line"``.
        coords: PCA coordinates ``[members, components]``.
        orders: Member orderings ``[members, 1 + shuffles]``, true order in column 0.
    """
    if shape == "circle":
        choices = [[0, 1], [1, 2]][: max(coords.shape[1] - 1, 0)]
        found = [circle_score(coords[:, p], orders, len(orders)) for p in choices]
    else:
        choices = [[k] for k in range(min(SHOWN, coords.shape[1]))]
        found = [spearman_columns(coords[:, k], orders).abs() for (k,) in choices]
    if not found:
        return torch.zeros(orders.shape[1]), []
    stacked = torch.stack(found)
    return stacked.max(dim=0).values, [k + 1 for k in choices[int(stacked[:, 0].argmax())]]


def family_manifold(
    family: str, rows: torch.Tensor, threshold: float, scales: torch.Tensor | None = None
) -> FamilyManifold:
    """The PCA and shape of one family's ``rows`` (members in order, poles as columns).

    ``threshold`` is in the audited pole's units. The PCA sees ``rows`` divided by
    ``scales`` (:func:`scaled`), when given.

    Args:
        family: Key in :data:`FAMILIES` naming the ordered word set.
        rows: Pole strengths ``[members, poles]`` in family order.
        threshold: Minimum audited-pole strength counted as an active member.
        scales: Optional per-pole peak scales used before PCA.

    Returns:
        A :class:`FamilyManifold` holding explained variance, score, permutation p-value, and
        pole share.

    Examples:
        >>> result = family_manifold("weekdays", torch.zeros(7, 2), threshold=0.5)
        >>> (result.family, result.active_members, result.score)
        ('weekdays', 0, 0.0)
    """
    shape = FAMILIES[family][0]
    coords, variances, vt = pca(rows if scales is None else scaled(rows, scales))
    if not float(variances.sum()) > 0:  # nothing varies: no shape and no components
        coords = coords[:, :0]
    rng = torch.Generator().manual_seed(len(rows))  # fixed: a record always replays
    orders = torch.stack(
        [
            torch.arange(len(rows)),
            *(torch.randperm(len(rows), generator=rng) for _ in range(SHUFFLES)),
        ],
        dim=1,
    )
    scores, components = _best(shape, coords, orders)
    score = float(scores[0])
    cutoff = score - 1e-9
    shuffled = scores[1:]
    beaten = int((shuffled >= cutoff).sum())  # pragma: no mutate, equivalent: slack
    share = float((vt[[c - 1 for c in components], 0] ** 2).sum())
    plane = sorted((float(variances[c - 1]) for c in components), reverse=True)
    round_ = plane[1] / plane[0] if shape == "circle" and len(plane) == 2 and plane[0] else None
    return FamilyManifold(
        family=family, shape=shape, members=len(rows),
        active_members=int((rows[:, 0] >= threshold).sum()),
        explained_variance=ratios(variances), components=components,
        score=round(score, 4), p_value=round((1 + beaten) / (1 + SHUFFLES), 4),
        pole_share=round(share, 4),
        roundness=None if round_ is None else round(round_, 4),
    )  # fmt: skip


def manifold_check(
    runner: NeuronHookRunner,
    layer: int,
    poles: list[ManifoldPole],
    examples: Sequence[ActivatingExample],
    skip_first: bool = False,
) -> ManifoldCheck:
    """Measure the check for ``poles[0]`` and its partners in ``layer``.

    Args:
        runner: Hook runner holding the model and tokenizer.
        layer: Decoder layer index to read.
        poles: Audited pole first, followed by its partner poles.
        examples: Top activating examples used to scale and score the activating set.
        skip_first: Skip position 0 when measuring each example's peak.

    Returns:
        A :class:`ManifoldCheck` summarizing the activating-set PCA and every measured family.

    Examples:
        >>> from types import SimpleNamespace
        >>> tok = lambda text, return_offsets_mapping=True: {"offset_mapping": []}
        >>> runner = SimpleNamespace(
        ...     tokenizer=tok,
        ...     layer_activations=lambda text, layers: {0: torch.zeros(1, 1, 2)},
        ... )
        >>> poles = [ManifoldPole(neuron_idx=0, pole="positive")]
        >>> check = manifold_check(runner, 0, poles, [])
        >>> (check.activating_examples, check.families)
        (0, [])
    """
    max_act = max((e.max_activation for e in examples), default=0.0)
    measured = [peak_vector(runner, layer, poles, e, skip_first) for e in examples]
    peaks = [p for p, _ in measured]
    scales = torch.stack([s for _, s in measured]).max(dim=0).values if measured else None
    variances = pca(scaled(torch.stack(peaks), scales))[1] if peaks else torch.tensor(())
    families = []
    for family, (_, words) in FAMILIES.items():
        vectors = [word_vector(runner, layer, poles, w) for w in words]
        if all(v is not None for v in vectors):
            rows = torch.stack(vectors)
            threshold = ACTIVATION_THRESHOLD * max_act
            families.append(family_manifold(family, rows, threshold, scales))
    return ManifoldCheck(
        poles=poles,
        activating_examples=len(peaks),
        activating_explained_variance=ratios(variances),
        participation_ratio=participation_ratio(variances),
        families=families,
    )
