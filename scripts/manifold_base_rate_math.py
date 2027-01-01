"""Batched scoring of the multi-dimensional feature check, for its base rate (#8531).

``openinterpretability.harness.scoring.manifold.family_manifold`` scores one family of one pole. The
base rate needs millions of control sets. :func:`score_batch` gives the same score and
p-value for many row matrices at once. ``tests/test_manifold_base_rate_script.py`` checks
that the two agree.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch

from openinterpretability.core.stats import rank_columns
from openinterpretability.harness.scoring.manifold import FAMILIES, SHOWN, SHUFFLES

# A component with less than this share of the variance is rounding noise, not a shape.
NOISE_SHARE = 1e-9
CHUNK = 4096  # matrices scored at once; it bounds the memory, not the result
SETS = 199  # control sets for each family
NEAREST = 40  # words of the nearest frequency that a member's control is drawn from
MIN_COUNT = 5  # occurrences that a control word needs
FREQUENCY = ("NeelNanda/pile-10k", "127bfedcd5047750df5ccf3a12979a47bfa0bafa",
             "data/train-00000-of-00001-4746b8785c874cc7.parquet")  # fmt: skip
# Words with an order of their own, which no control set may hold.
ORDERED = frozenset((
    "zero", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty",
    "ninety", "hundred", "thousand", "million", "billion", "trillion", "dozen", "first",
    "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
    "eleventh", "twelfth", "once", "twice", "half", "single", "double", "triple", "spring",
    "summer", "autumn", "winter", "today", "tomorrow", "yesterday", "jan", "feb", "mar",
    "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "mon", "tue", "tues",
    "wed", "thu", "thur", "thurs", "fri", "sat", "sun",
))  # fmt: skip


@dataclass
class Scores:
    """One value per row matrix, in input order."""

    score: torch.Tensor
    p_value: torch.Tensor
    roundness: torch.Tensor  # 0 for a line, and for a circle with no first variance
    noise: torch.Tensor  # True when a scored component has no variance


def orders(n: int) -> torch.Tensor:
    """Give the check's own orders of ``n`` members: the true one, then the shuffled ones.

    Args:
        n: The number of members.

    Returns:
        Places ``[n, 1 + SHUFFLES]``, the same as ``family_manifold`` draws.

    >>> orders(3)[:, 0].tolist()
    [0, 1, 2]
    """
    rng = torch.Generator().manual_seed(n)
    shuffled = [torch.randperm(n, generator=rng) for _ in range(SHUFFLES)]
    return torch.stack([torch.arange(n), *shuffled], dim=1)


def _line(coords: torch.Tensor, places: torch.Tensor) -> tuple[torch.Tensor, list[list[int]]]:
    """Score each component of each matrix as a line, for every order.

    Args:
        coords: PCA coordinates ``[batch, members, components]``.
        places: The orders ``[members, m]``.
    """
    batch, n, k = coords.shape
    mid = (n - 1) / 2
    flat = coords.permute(1, 0, 2).reshape(n, batch * k)
    ranks = rank_columns(flat).double().reshape(n, batch, k).to(places.device) - mid
    target = places.double() - mid
    dots = torch.einsum("nbk,nm->kbm", ranks, target)
    norm = torch.sqrt((ranks**2).sum(0) * (target[:, 0] ** 2).sum()).T[:, :, None]
    rho = torch.where(norm > 0, dots / norm.clamp_min(1e-300), torch.zeros_like(dots))
    return rho.abs(), [[c] for c in range(k)]


def _circle(coords: torch.Tensor, places: torch.Tensor) -> tuple[torch.Tensor, list[list[int]]]:
    """Score planes 1-2 and 2-3 of each matrix as a circle, for every order.

    Args:
        coords: PCA coordinates ``[batch, members, components]``.
        places: The orders ``[members, m]``.
    """
    n = coords.shape[1]
    planes = [[0, 1], [1, 2]][: max(coords.shape[2] - 1, 0)]
    coords = coords.to(places.device)
    turn = torch.exp(2j * math.pi * places.double() / n)
    found = []
    for a, b in planes:
        z = torch.exp(1j * torch.atan2(coords[:, :, b], coords[:, :, a]))
        found.append(torch.maximum((z @ turn.conj()).abs(), (z @ turn).abs()) / n)
    return torch.stack(found), planes


def score_batch(shape: str, rows: torch.Tensor, device: str = "cpu") -> Scores:
    """Score many families at once, as ``family_manifold`` scores one.

    Args:
        shape: ``circle`` or ``line``.
        rows: Scaled strengths ``[batch, members, poles]``, members in order.
        device: Where the shuffled orders are scored. The SVD stays on the CPU, as in a scan.

    Returns:
        The scores of every matrix.

    >>> ramp = torch.arange(12.0)[None, :, None].repeat(1, 1, 2)
    >>> round(float(score_batch("line", ramp).score[0]), 4)
    1.0
    """
    places = orders(rows.shape[1]).to(device)
    parts = [_score(shape, part, places) for part in rows.split(CHUNK)]
    return Scores(*(torch.cat(column) for column in zip(*parts, strict=True)))


def _score(shape: str, rows: torch.Tensor, places: torch.Tensor) -> tuple:
    """Score one chunk, as the fields of :class:`Scores`.

    Args:
        shape: ``circle`` or ``line``.
        rows: Scaled strengths ``[batch, members, poles]``.
        places: The orders, on the device that scores them.
    """
    z = rows.double() - rows.double().mean(dim=1, keepdim=True)
    u, s, _ = torch.linalg.svd(z, full_matrices=False)
    variances = s**2
    total = variances.sum(1)
    coords = (u * s[:, None, :])[:, :, :SHOWN]
    table, choices = (_circle if shape == "circle" else _line)(coords, places)
    best = table.max(dim=0).values
    score = best[:, 0]
    p = (1 + (best[:, 1:] >= score[:, None] - 1e-9).sum(1)) / places.shape[1]
    picked = torch.tensor(choices)[table[:, :, 0].argmax(dim=0).cpu()]
    used = variances.gather(1, picked)
    flat = ~(total > 0)  # nothing varies: the check scores 0 with p = 1
    smallest = used.min(dim=1).values
    largest = used.max(dim=1).values
    safe = largest.clamp_min(1e-300)
    roundness = smallest / safe if shape == "circle" else torch.zeros_like(total)
    score, p = score.cpu().clone(), p.double().cpu().clone()
    score[flat], p[flat], roundness[flat] = 0.0, 1.0, 0.0
    return score, p, roundness, ~flat & (smallest < NOISE_SHARE * total)


def without_frequency(rows: torch.Tensor, log_frequency: torch.Tensor) -> torch.Tensor:
    """Take the linear effect of log frequency out of each pole's strengths.

    Args:
        rows: Strengths ``[batch, members, poles]``.
        log_frequency: The members' log frequency ``[members]``.

    Returns:
        The residuals, in the same shape.

    >>> f = torch.tensor([0.0, 1.0, 2.0])
    >>> without_frequency(3 * f[None, :, None], f).abs().max().item() < 1e-9
    True
    """
    f = log_frequency.double() - log_frequency.double().mean()
    x = rows.double() - rows.double().mean(dim=1, keepdim=True)
    slope = torch.einsum("bnp,n->bp", x, f) / (f**2).sum()
    left = x - f[None, :, None] * slope[:, None, :]
    # A pole that only follows frequency leaves rounding noise. Set it to 0.
    small = (left**2).sum(1) <= 1e-20 * (x**2).sum(1)
    return torch.where(small[:, None, :], torch.zeros_like(left), left)


def matched_p(real: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
    """Give the share of control sets that score at least as high as the real family.

    Args:
        real: The real scores ``[batch]``.
        control: The control sets' scores on the same poles ``[batch, sets]``.

    Returns:
        ``(1 + sets at least as high) / (1 + sets)`` for each pole.

    >>> matched_p(torch.tensor([0.9]), torch.tensor([[0.1, 0.95, 0.2]])).tolist()
    [0.5]
    """
    return (1 + (control >= real[:, None] - 1e-9).sum(1)) / (1 + control.shape[1])


def word_counts(texts: Iterable[str]) -> Counter:
    """Count the words of ``texts``, with their case.

    Args:
        texts: The documents.

    Returns:
        The count of each run of ASCII letters.

    >>> word_counts(["One day, one way."])["one"]
    1
    """
    counts: Counter = Counter()
    for text in texts:
        counts.update(re.findall(r"[A-Za-z]+", text))
    return counts


def candidates(word: str, counts: Counter, length, nearest: int = NEAREST) -> list[str]:
    """List the control words of one member, nearest frequency first.

    Args:
        word: The family's member.
        counts: The corpus count of each word.
        length: Gives a word's number of tokens inside a sentence.
        nearest: Maximum candidate pool size.

    Returns:
        Up to ``nearest`` words with the member's case and number of tokens.

    >>> candidates("two", Counter(two=50, cat=49, Dog=50, first=50, sun=9), len)
    ['cat']
    """
    members = {w.lower() for _, words in FAMILIES.values() for w in words}
    target, tokens = math.log(max(counts[word], 1)), length(word)
    near = sorted(
        (abs(math.log(c) - target), w)
        for w, c in counts.items()
        if c >= MIN_COUNT and len(w) > 2 and w.istitle() == word.istitle()
        and (w.istitle() or w.islower()) and w.lower() not in members | ORDERED
    )  # fmt: skip
    found: list[str] = []
    for _, w in near:
        if len(found) == nearest:
            break
        if length(w) == tokens:
            found.append(w)
    return found


def control_sets(
    words: Sequence[str], counts: Counter, length, seed: int, nearest: int = NEAREST
) -> list[list[str]]:
    """Draw :data:`SETS` control sets for one family, with no word twice in a set.

    Args:
        words: The family's members, in order.
        counts: The corpus count of each word.
        length: Gives a word's number of tokens inside a sentence.
        seed: The seed of the draw.
        nearest: Candidate pool size per member.

    Returns:
        The control sets, each in the order of the members that its words replace.
    """
    rng = random.Random(seed)
    pools = [candidates(w, counts, length, nearest=nearest) for w in words]
    sets = []
    for _ in range(SETS):
        chosen: list[str] = []
        for pool in pools:
            chosen.append(rng.choice([w for w in pool if w not in chosen]))
        sets.append(chosen)
    return sets


def frequency_counts() -> Counter:
    """Count the words of the pinned frequency corpus."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    repo, revision, name = FREQUENCY
    path = hf_hub_download(repo, name, repo_type="dataset", revision=revision)
    return word_counts(pq.read_table(path, columns=["text"])["text"].to_pylist())


def columns(poles: Sequence[Sequence], width: int) -> list[int]:
    """Give each pole's column in :func:`word_table`.

    Args:
        poles: ``(neuron, sign)`` pairs.
        width: The layer's MLP width.

    Returns:
        The columns.

    >>> columns([(3, "positive"), (3, "negative")], 10)
    [3, 13]
    """
    return [n + (width if sign == "negative" else 0) for n, sign in poles]
