"""Proxy prompts for a benchmark's missed copies, checked by ablation (#15498, part 3).

A proxy is a prompt from ordinary text outside the benchmark. Its next token is in the passage
already, and the model misses it, as in a LAMBADA missed copy (:mod:`..diagnose`). The routes
of the benchmark's failures do not split them from the right items, so the match of a proxy is
causal. Each unit of the failures' common route is set to its mean, one at a time. The
unit's effect on the right token's log-probability is the proxy's *effect vector*. A proxy
matches when its vector points the same way as the benchmark failures' mean vector, further
than a random permutation of the units does.

The proxies pass the leakage guard (:mod:`..leakage`), and a row holds the text of a proxy
only. No row holds text of the benchmark.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Callable, Sequence

from openinterpretability.explain.explain_groups import HEAD

SEED = 15498
RANK_FROM, RANK_TO = 2, 30  # the right token is near the top: the benchmark's median is 10 to 13
MIN_TOKENS, MAX_TOKENS = 12, 64  # the passage's length, as the benchmark's
UNITS = 20  # units in the common route
SHUFFLES = 1000  # permutations for the null of the cosine
QUANTILE = 0.95  # the null's threshold


def parse_unit(name: str) -> tuple[int, int, str]:
    """The unit key of a unit's short name.

    Args:
        name: A name from :func:`.diagnose.unit_name`.

    Returns:
        ``(layer, index, pole)``, where the pole of an attention head is ``HEAD``.

    Examples:
        >>> parse_unit("L3-N7-positive"), parse_unit("L3-H2") == (3, 2, HEAD)
        ((3, 7, 'positive'), True)
    """
    layer, index, *pole = name.split("-")
    if pole:
        return int(layer[1:]), int(index[1:]), pole[0]
    return int(layer[1:]), int(index[1:]), HEAD


def common_units(routes: Sequence[Sequence[str]], top: int = UNITS) -> list[str]:
    """The units that most routes hold.

    Args:
        routes: The routes of the failures.
        top: The most units to keep.

    Returns:
        The units, the most common first. A tie goes to the earlier name.

    Examples:
        >>> common_units([("a", "b"), ("b", "c"), ("b", "a")], top=2)
        ['b', 'a']
    """
    count = Counter(unit for route in routes for unit in set(route))
    return sorted(count, key=lambda unit: (-count[unit], unit))[:top]


def is_missed_copy(logits: Sequence[float], target: int, context: Sequence[int]) -> bool:
    """True when the right token is in the passage, and the model puts it low but near.

    Args:
        logits: The prediction.
        target: The right token.
        context: The passage's tokens.

    Returns:
        Whether the right token is in ``context``, and its rank is from ``RANK_FROM`` to
        ``RANK_TO``.

    Examples:
        >>> scores = [0.0, 3.0, 2.0, 1.0]
        >>> is_missed_copy(scores, 2, [2]), is_missed_copy(scores, 1, [1])
        (True, False)
        >>> is_missed_copy(scores, 2, [0]), is_missed_copy(scores, 3, [3, 3])
        (False, True)
    """
    rank = 1 + sum(score > logits[target] for score in logits)
    return target in context and RANK_FROM <= rank <= RANK_TO


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """The cosine of two vectors, and 0 when one is zero.

    Args:
        a: The first vector.
        b: The second vector, of the same length.

    Returns:
        The cosine.

    Examples:
        >>> round(cosine([1, 0], [1, 1]), 3), cosine([0, 0], [1, 1])
        (0.707, 0.0)
    """
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / norm if norm else 0.0


def mean_vector(vectors: Sequence[Sequence[float]]) -> list[float]:
    """The mean of equal vectors.

    Args:
        vectors: At least one vector.

    Returns:
        The mean, unit by unit.

    Examples:
        >>> mean_vector([[1, 3], [3, 5]])
        [2.0, 4.0]
    """
    return [sum(column) / len(vectors) for column in zip(*vectors, strict=True)]


def null_cosine(
    reference: Sequence[float], effects: Sequence[Sequence[float]], seed: int = SEED,
    shuffles: int = SHUFFLES, quantile: float = QUANTILE,
) -> float:  # fmt: skip
    """The threshold above which an effect vector points with the reference by more than chance.

    Each shuffle permutes the units of the reference, and takes the cosine with a proxy's
    vector. The threshold is a quantile of those cosines over all proxies.

    Args:
        reference: The benchmark failures' mean effect vector.
        effects: The proxies' effect vectors.
        seed: The seed of the permutations.
        shuffles: The permutations.
        quantile: The share of the null that is below the threshold.

    Returns:
        The threshold, or 1.0 when there is no proxy.

    Examples:
        >>> null_cosine([1.0, 2.0, 3.0], [], shuffles=5)
        1.0
        >>> 0.0 < null_cosine([1.0, 2.0, 3.0], [[1.0, 2.0, 3.0]], shuffles=50) <= 1.0
        True
    """
    if not effects:
        return 1.0
    rng = random.Random(seed)
    values = []
    for _ in range(shuffles):
        shuffled = list(reference)
        rng.shuffle(shuffled)
        values.append(cosine(shuffled, effects[rng.randrange(len(effects))]))
    values.sort()
    return values[min(len(values) - 1, int(quantile * len(values)))]


def copy_sites(
    tokenizer, text: str, rng: random.Random, low: int = MIN_TOKENS, high: int = MAX_TOKENS,
) -> list[tuple[str, int]]:  # fmt: skip
    """The places of a text where the next token is in the passage already.

    One place of each text, so that a long text does not fill the set. A site is a passage of
    ``low`` to ``high`` tokens, and the token after it.

    Args:
        tokenizer: The model's tokenizer.
        text: A text of the corpus.
        rng: Chooses the place.
        low: The fewest tokens in the passage.
        high: The most tokens in the passage.

    Returns:
        ``[(passage, token)]``, with at most one pair.

    Examples:
        >>> from types import SimpleNamespace
        >>> words = SimpleNamespace(encode=lambda t, add_special_tokens: t.split(),
        ...                         decode=lambda ids: " ".join(ids))
        >>> copy_sites(words, "a b c a", random.Random(0), low=3, high=9)
        [('a b c', 'a')]
        >>> copy_sites(words, "a b c d", random.Random(0), low=3, high=9)
        []
    """
    ids = tokenizer.encode(text, add_special_tokens=False)
    places = [p for p in range(low, min(high, len(ids) - 1) + 1) if ids[p] in ids[:p]]
    if not places:
        return []
    place = rng.choice(places)
    return [(tokenizer.decode(ids[:place]), ids[place])]


def gather(
    texts: Sequence[str], find: Callable[[str, random.Random], list[tuple[str, int]]],
    contexts: Sequence[str], seed: int = SEED,
) -> tuple[list[tuple[str, int]], int]:  # fmt: skip
    """The sites of the texts that the benchmark does not hold.

    Args:
        texts: The corpus texts, in order.
        find: Gives the sites of one text (:func:`copy_sites`).
        contexts: The benchmark's contexts.
        seed: The seed of the place in each text.

    Returns:
        The ``(passage, token)`` sites, and the count of those that the leakage guard dropped.

    Examples:
        >>> sites = lambda text, rng: [(text, 1)]
        >>> gather(["the cat sat", "a dog"], sites, ["The Cat"])
        ([('a dog', 1)], 1)
    """
    from openinterpretability.fix.leakage import leaked

    rng = random.Random(seed)
    found = [site for text in texts for site in find(text, rng)]
    bad = set(leaked([passage for passage, _ in found], contexts))
    kept = [site for site in found if site[0] not in bad]
    return kept, len(found) - len(kept)


def proxy_rows(
    header: dict, units: Sequence[str], reference: Sequence[float],
    proxies: Sequence[dict], controls: Sequence[dict],
    seed: int = SEED, shuffles: int = SHUFFLES,
) -> list[dict]:  # fmt: skip
    """The lines of ``proxies.jsonl``.

    Args:
        header: The run's settings.
        units: The common units, in the order of the vectors.
        reference: The benchmark failures' mean effect vector.
        proxies: The sites that are missed copies: ``prompt``, ``token``, ``rank``, ``effect``.
        controls: Surface sites, which pass no behaviour test: the baseline of part 4.
        seed: The seed of the null.
        shuffles: The null's permutations.

    Returns:
        The rows, each with its ``table``. A proxy row has its ``cosine``, and ``matched``:
        the cosine is above the null.

    Examples:
        >>> proxy = {"prompt": "p", "token": "t", "rank": 4, "effect": [1.0, 0.0]}
        >>> rows = proxy_rows({"model": "m"}, ["u", "v"], [1.0, 0.0], [proxy], [], shuffles=20)
        >>> [r["table"] for r in rows], rows[2]["cosine"]
        (['metadata', 'units', 'proxy'], 1.0)
    """
    cut = null_cosine(reference, [p["effect"] for p in proxies], seed, shuffles)
    return [
        {"table": "metadata", **header, "cosine_null": cut, "proxies": len(proxies),
         "matched": sum(cosine(reference, p["effect"]) > cut for p in proxies)},
        {"table": "units", "units": list(units), "reference": list(reference)},
        *({"table": "proxy", "arm": "mechanism", **p, "cosine": cosine(reference, p["effect"]),
           "matched": cosine(reference, p["effect"]) > cut} for p in proxies),
        *({"table": "proxy", "arm": "surface", **p} for p in controls),
    ]  # fmt: skip


def effect_vector(runner, means, prompt: str, token: int, units: Sequence[str]) -> list[float]:
    """The change of the right token's log-probability when each unit is set to its mean.

    Args:
        runner: The model's runner.
        means: Each unit's corpus mean.
        prompt: The passage.
        token: The right token.
        units: The unit names, from :func:`common_units`.

    Returns:
        One change for each unit: the log-probability with the unit ablated, less the
        log-probability without.
    """
    from openinterpretability.explain import logits_with, mean_ablation

    base = logits_with(runner, prompt, {}, -1).log_softmax(-1)[
        token
    ]  # pragma: no mutate, equivalent: None is no hook
    out = []
    for name in units:
        ablated = mean_ablation([parse_unit(name)], means, runner)
        out.append(float(logits_with(runner, prompt, ablated, -1).log_softmax(-1)[token] - base))
    return out
