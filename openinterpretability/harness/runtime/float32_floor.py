"""The float32 floor of each layer, from the attention scores that its MLP sees (#8595).

A float32 rounding of an attention score of size S moves it by about S × 2⁻²⁴. When a
model's scores are large, that rounding moves the softmax, and then every neuron after
it (``docs/analyses/pythia-float32-sensitivity.md``, #4749). We measured the records
of four models (``docs/analyses/float32-floor-fit.md``). The ``0.001 × scale`` term
allows most of a layer's float32 move. The part that it doesn't allow was at most
0.56 × S × 2⁻²⁴. S is the largest score that the layer's MLP sees.
``reproduce`` adds :func:`float32_floors` to the tolerance of a neuron pole.
"""

from __future__ import annotations

import weakref
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.core.schemas import NeuronIdentifier

if TYPE_CHECKING:
    from openinterpretability.harness.hooks import NeuronHookRunner

# The spacing of float32 numbers near 1, relative to the number. A rounding of S moves
# it by up to about S × 2⁻²⁴.
FLOAT32_STEP = 2.0**-24
# The floor is this many times S × 2⁻²⁴. The floor must cover a record's excess. The
# excess is the move less the part that ``0.001 × scale`` allows. Over 60 record texts,
# the largest excess was 0.56 × S × 2⁻²⁴. The probe text finds 0.58 to 0.96 of their S, so
# 1.5 is at least 1.5 times the largest excess. docs/analyses/float32-floor-fit.md gives
# the data. At 1.5, a 10% edit of a negative pole's peak still fails on Pythia-70m L5.
FLOOR_FACTOR = 1.5
# The fixed text that measures the scores. The largest scores of a model come at its
# first tokens (attention sinks), so any text of some length finds them.
PROBE_TEXT = "The quick brown fox jumps over the lazy dog. " * 8

# Each model's floors, measured once. The key is the model, so a runner that is made
# again for the same model doesn't measure again.
_FLOORS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


@contextmanager
def score_sizes(n_layers: int) -> Iterator[list[float]]:
    """Yield a list that holds each layer's largest |scaled attention score|.

    Each call of ``scaled_dot_product_attention`` is one layer, in order. The score is
    ``q·k × scale`` over the causal (used) entries only; a pass holds one text, so no
    entry is padding. After the block, the attribute ``calls`` of the list gives the
    number of calls.

    Args:
        n_layers: The model's number of layers (attention calls per pass).

    Yields:
        The list of sizes, one for each layer, filled in as the model runs.

    Example:
        >>> q = torch.tensor([[[[1.0, 0.0], [0.0, 2.0]]]])  # 1 text, 1 head, 2 tokens
        >>> with score_sizes(1) as sizes:
        ...     _ = F.scaled_dot_product_attention(q, q, q, is_causal=True)
        >>> round(sizes[0], 3), sizes.calls  # 4 × 2^-0.5: the second token's own key
        (2.828, 1)
    """
    sizes = _Sizes([0.0] * n_layers)
    real = F.scaled_dot_product_attention

    def wrapped(q, k, v, *args, scale=None, **kwargs):
        """Record the largest causal score, then call the real function.

        Args:
            q: The queries.
            k: The keys.
            v: The values.
            args: The other positional arguments of the real function.
            scale: The score scale, or None for ``1/√d``.
            kwargs: The other keyword arguments of the real function.
        """
        # Compute the scores in float64, so the size itself has no float32 rounding.
        s = scale if scale is not None else q.shape[-1] ** -0.5
        # Grouped-query attention (``enable_gqa``) gives fewer key heads than query
        # heads. Each key head serves a group of query heads that are next to each other.
        keys = k.repeat_interleave(q.shape[-3] // k.shape[-3], dim=-3)
        scores = (q.double() @ keys.double().transpose(-2, -1)) * s
        # The causal mask: a query sees only its own key and the keys before it.
        rows, cols = scores.shape[-2:]
        used = torch.ones(rows, cols, dtype=torch.bool, device=scores.device).tril(cols - rows)
        i = sizes.calls % n_layers
        sizes[i] = max(sizes[i], scores[..., used].abs().max().item())
        sizes.calls += 1
        return real(q, k, v, *args, scale=scale, **kwargs)

    # Patch the function that the models call, and always put the real one back.
    F.scaled_dot_product_attention = wrapped
    try:
        yield sizes
    finally:
        F.scaled_dot_product_attention = real


class _Sizes(list):
    """A list of score sizes that also counts the attention calls."""

    calls: int = 0


def scores_seen(sizes: Sequence[float], parallel: bool) -> list[float]:
    """The largest attention score that each layer's MLP sees, from each layer's own scores.

    In a sequential block, the MLP of layer L sees the attention of layers 0 to L. In a
    parallel block (Pythia), it sees layers 0 to L − 1 only, and layer 0's MLP sees none.

    Args:
        sizes: Each layer's largest |scaled attention score|, in order.
        parallel: True for a parallel block.

    Returns:
        One size for each layer.

    Example:
        >>> scores_seen([5.0, 100.0, 2.0], parallel=False)
        [5.0, 100.0, 100.0]
        >>> scores_seen([5.0, 100.0, 2.0], parallel=True)
        [0.0, 5.0, 100.0]
    """
    seen, top = [], 0.0
    for size in sizes:
        if not parallel:
            top = max(top, size)
        seen.append(top)
        top = max(top, size)
    return seen


def float32_floors(runner: NeuronHookRunner) -> list[float]:
    """Each layer's float32 floor: ``FLOOR_FACTOR × S × 2⁻²⁴``, in activation units.

    S is the largest attention score that the layer's MLP sees on :data:`PROBE_TEXT`. A
    model whose config gives no number of heads (a test model with no attention) has a
    floor of 0 everywhere.

    Args:
        runner: The runner of the model.

    Returns:
        One floor for each layer.

    Raises:
        ArchitectureNotSupportedError: The model has a config, but its attention doesn't
            call ``scaled_dot_product_attention`` (eager attention, for example).
    """
    model = runner.model
    if model in _FLOORS:
        return _FLOORS[model]
    n_layers = len(runner.layers)
    try:
        _ = runner.n_heads
    except ArchitectureNotSupportedError:
        return [0.0] * n_layers
    with score_sizes(n_layers) as sizes, torch.no_grad():
        model(**runner.encode(PROBE_TEXT))
    if not sizes.calls:
        raise ArchitectureNotSupportedError(
            "the float32 floor reads the attention scores through SDPA, and the model made "
            'no SDPA call; load it with attn_implementation="sdpa"'
        )
    # GPT-NeoX (Pythia) says in its config whether its blocks are parallel. A default of
    # None gives False too.
    parallel = bool(getattr(model.config, "use_parallel_residual", False))  # pragma: no mutate
    floors = [FLOOR_FACTOR * s * FLOAT32_STEP for s in scores_seen(sizes, parallel)]
    _FLOORS[model] = floors
    return floors


def unit_floors(ident, runner: NeuronHookRunner) -> list[float]:
    """Each layer's float32 floor for a neuron pole, and none for another unit.

    Args:
        ident: The unit's identifier.
        runner: The runner of the unit's model.

    Returns:
        One floor for each layer, or an empty list for a unit that isn't a neuron pole.
    """
    return float32_floors(runner) if isinstance(ident, NeuronIdentifier) else []
