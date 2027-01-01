"""A sample of the windows on which a unit fires only weakly, from across the scan (#9072).

The proposer prompt shows weak-band snippets (#8946). Snippets from the top examples'
windows show text near the peaks only. The reviewer's hard negatives fail on other text,
where a broad unit fires weakly. So the scan also samples windows whose peak is in the
weak band, from every piece that it read.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import TYPE_CHECKING

from openinterpretability.core.analysis.examples import WEAK_BAND_TOP, WEAK_SAMPLE
from openinterpretability.core.schemas import ActivatingExample, ReviewPolicy

if TYPE_CHECKING:
    from openinterpretability.harness.scanning.scan import Piece, TopExamples

WEAK_BEFORE, WEAK_AFTER = 24, 8  # tokens that a weak-band sample keeps before and after its peak


def weak_band_sample(
    top: TopExamples,
    tokenizer,
    examples: Sequence[ActivatingExample],
    skip_first: bool = False,
    n: int = WEAK_SAMPLE,
    seed: int = 0,
) -> list[ActivatingExample]:
    """Return up to ``n`` windows whose peak is in the weak band, sampled across the scan (#9072).

    The band is from the activation line to :data:`WEAK_BAND_TOP` × the unit's max. The max
    is the peak of ``examples[0]``, so the sample is drawn after the pass, from every piece
    that ``top`` holds. A piece that overlaps a top example or an earlier sample is not
    taken. Each sample is cut to its peak, with :data:`WEAK_BEFORE` tokens before it and
    :data:`WEAK_AFTER` after, so the evidence stays small.

    Args:
        top: The scan's candidates, after the call to ``top.top()`` that gave ``examples``.
        tokenizer: Decodes the token ids.
        examples: The scan's top examples, strongest first.
        skip_first: Leave out each piece's first token (a unit with a first-token floor).
        n: The most windows to return.
        seed: The seed of the sample, so a scan gives the same sample again.

    Returns:
        The sampled windows, strongest peak first. Empty when the unit never fires.

    Examples:
        >>> from openinterpretability.harness.scanning.scan import TopExamples
        >>> weak_band_sample(TopExamples(), None, [])
        []
    """
    scale = examples[0].max_activation if examples else 0.0
    if scale <= 0:
        return []
    low, high = ReviewPolicy().activation_threshold * scale, WEAK_BAND_TOP * scale
    start = int(skip_first)
    # Every piece whose peak is in the band, then a seeded shuffle: a uniform sample.
    band = [
        (piece, ids, values)
        for piece, ids, values in top.candidates
        if len(values) > start and low <= max(values[start:]) < high
    ]
    random.Random(seed).shuffle(band)
    # The top examples are in the prompt already, so a window that overlaps one is not new.
    taken: list[Piece] = list(top.kept)
    sample: list[ActivatingExample] = []
    for piece, ids, values in band:
        if len(sample) == n:
            break
        if any(piece.overlaps(other) for other in taken):
            continue
        taken.append(piece)
        sample.append(_crop(tokenizer, ids, values, values.index(max(values[start:]), start)))
    return sorted(sample, key=lambda ex: -ex.max_activation)


def _crop(tokenizer, ids: list[int], values: list[float], peak: int) -> ActivatingExample:
    """Return the tokens around ``peak`` as an example, with ``peak`` as its peak.

    Args:
        tokenizer: Decodes the token ids.
        ids: The piece's token ids.
        values: The piece's strengths, one for each token.
        peak: The index of the band token.
    """
    lo, hi = max(0, peak - WEAK_BEFORE), min(len(ids), peak + WEAK_AFTER + 1)
    return ActivatingExample(
        text=tokenizer.decode(ids[lo:hi]),
        tokens=[tokenizer.decode([i]) for i in ids[lo:hi]],
        activations=[round(v, 5) for v in values[lo:hi]],
        max_activation=values[peak],
        max_token_index=peak - lo,
    )
