"""One pass over a corpus that gathers everything an audit needs about a neuron pole.

For every non-padding token, it records three things:

- the pole strength, for the top examples and histogram;
- the whole layer's activations, for partner neuron poles (co-activation lift, Spearman,
  Pearson);
- the token id and position, for the confound profile.

Documents are scanned whole by default. With ``window_tokens``, each is cut into
overlapping windows that start every ``stride`` tokens. So a long document is read in
full without one huge forward pass. Every token still counts once in the statistics. It
counts in the first window after the first that reaches it. There it has at least
``window_tokens - stride`` tokens of context (the strided-perplexity convention).
A unit with a first-token floor (protocol 0.8) is above its line at the first token,
whatever the token. So its scan leaves first tokens out of its scale, histogram and
top-example ranking (:func:`settle`). That is decided after the pass, so every scan
keeps whether each counted token is its piece's first.
Top examples are windows, decoded back to text so a record re-measures them as the
scan did, and no two overlap.

Each forward pass yields a :class:`Chunk`: the whole layer's activations on every real
token of its pieces. Given a :class:`~openinterpretability.harness.scanning.layer_cache.LayerCache`,
a scan
stores its chunks, and a later scan of any neuron in that layer replays them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from openinterpretability.core.schemas import (
    ActivatingExample,
    ConfoundProfile,
    CorrelatedNeuron,
    Pole,
    ReviewPolicy,
)
from openinterpretability.harness.hooks import Inputs, NeuronHookRunner, pole_strength
from openinterpretability.harness.readouts.covariance import PartnerSearch
from openinterpretability.harness.scanning.annotations import LabelPass, Tagger, TokenLabels
from openinterpretability.harness.scanning.confounds import ConfoundAccumulator
from openinterpretability.harness.scanning.scan_backend import (
    forward_chunks,
    rescore_scan,
    with_ane_fallback,
)
from openinterpretability.harness.scanning.scan_pieces import (  # noqa: F401 - re-exported
    BATCH_TOKENS,
    Batch,
    Chunk,
    Piece,
    TopExamples,
    cut_pieces,
    default_stride,
    plan_batches,
)
from openinterpretability.harness.scanning.weak_band import weak_band_sample

if TYPE_CHECKING:
    from openinterpretability.harness.scanning.layer_cache import LayerCache


@dataclass
class ScanResult:
    """What one scan found: top examples, every counted strength, partners and confounds."""

    examples: list[ActivatingExample]
    values: list[float]  # every scanned token's pole strength, each token once
    correlated: list[CorrelatedNeuron]
    confounds: ConfoundProfile
    windows: int = 0  # forward-pass inputs: documents, or windows of them
    opposite: OppositeScan | None = None  # the neuron's other pole, from the same pass
    # Protocol 0.8: first tokens are left out of examples and values (see ``settle``).
    first_token_floor: bool = False
    weak_examples: list[ActivatingExample] = field(default_factory=list)  # weak_band_sample


@dataclass
class OppositeScan:
    """The neuron's other pole, from the same pass: its top examples and strengths."""

    pole: Pole
    examples: list[ActivatingExample]
    values: list[float]
    first_token_floor: bool = False


Strengths = Callable[[Inputs], torch.Tensor]


@torch.no_grad()
def first_position_share(
    runner: NeuronHookRunner, strengths: Strengths, line: float, batch_size: int = 8192
) -> float:
    """Return the share of the vocabulary on which ``strengths`` is at or above ``line``.

    This is at a text's first position, with special tokens left out. Attention there
    sees only the token itself. So this is a property of the weights, the same for every
    corpus.

    Args:
        runner: Model runner providing the tokenizer and forward passes.
        strengths: Callable mapping encoded inputs to pole strengths, or a cached reader.
        line: Activation threshold above which a vocabulary token counts as active.
        batch_size: Vocabulary tokens scored in one forward pass.

    Returns:
        The share, from 0 to 1.

    Examples:
        >>> from types import SimpleNamespace
        >>> strengths = SimpleNamespace(first_position=lambda: torch.tensor([0.0, 2.0]))
        >>> first_position_share(None, strengths, line=1.0)
        0.5
    """
    from openinterpretability.harness.scanning import first_position

    if reader := getattr(strengths, "first_position", None):  # a neuron's: computed once
        values = reader()
    else:
        values = first_position.strengths_of(runner, strengths, batch_size)
    return float((values >= line).sum()) / max(len(values), 1)


def has_first_token_floor(
    runner: NeuronHookRunner, strengths: Strengths, scale: float, policy: ReviewPolicy
) -> bool:
    """Return whether the unit has a first-token floor (protocol 0.8).

    It has one when it is active at the first position on at least
    ``policy.max_active_share`` of the vocabulary. Its line comes from ``scale``.

    Args:
        runner: Model runner used to score vocabulary tokens at position 0.
        strengths: Callable mapping encoded inputs to pole strengths.
        scale: Peak activation scale used to set the active threshold line.
        policy: Review policy supplying ``activation_threshold`` and ``max_active_share``.

    Returns:
        Whether it has the floor.

    Examples:
        >>> from types import SimpleNamespace
        >>> strengths = SimpleNamespace(first_position=lambda: torch.tensor([0.0, 2.0]))
        >>> has_first_token_floor(None, strengths, scale=2.0, policy=ReviewPolicy())
        True
        >>> has_first_token_floor(None, strengths, scale=0.0, policy=ReviewPolicy())
        False
    """
    if scale <= 0:
        return False
    line = policy.activation_threshold * scale
    return first_position_share(runner, strengths, line) >= policy.max_active_share


def settle(
    runner: NeuronHookRunner,
    strengths: Strengths,
    values: Sequence[float],
    first: Sequence[bool],
    top: TopExamples,
    k: int,
    labels: TokenLabels | None = None,
) -> tuple[list[ActivatingExample], list[float], bool]:
    """Return a scan's top examples, counted values, and whether it has a first-token floor.

    The floor is judged against the scale that the unit would have without first tokens.
    That is the top example's peak after its first token. It is the scale that the unit
    records if it has the floor. With the floor, first tokens are left out of the
    examples' ranking and of the values. Each example carries its peak token's ``labels``.

    If the unit does not fire after a first token, that scale is 0 and gives no line.
    Then the floor is judged against the peak with first tokens, which is the scale the
    record keeps and ``reproduce`` uses. A unit with the floor then has no examples
    above 0, and the scan stops on it.

    Args:
        runner: Model runner providing the tokenizer and vocabulary floor check.
        strengths: Callable mapping encoded inputs to pole strengths.
        values: Counted pole strength for each scanned token.
        first: Flag per counted token marking whether it is its piece's first token.
        top: Candidate collector holding every scanned piece's strengths.
        k: Maximum number of top non-overlapping examples to return.
        labels: Optional token-label store attaching peak token labels to examples.

    Returns:
        ``(examples, values, floor)``.
    """
    best = top.top(runner.tokenizer, 1, skip_first=True)  # pragma: no mutate, equivalent: best[0]
    scale = best[0].max_activation if best else 0.0
    if scale <= 0:  # active only at first tokens: judge against the peak with them
        best = top.top(runner.tokenizer, 1)  # pragma: no mutate, equivalent: only best[0] is read
        scale = best[0].max_activation if best else 0.0
    floor = has_first_token_floor(runner, strengths, scale, ReviewPolicy())
    kept = [v for v, f in zip(values, first, strict=True) if not f] if floor else list(values)
    return top.top(runner.tokenizer, k, skip_first=floor, labels=labels), kept, floor


def batches(
    runner: NeuronHookRunner, pieces: Sequence[Piece], batch_tokens: int = BATCH_TOKENS
) -> Iterator[Batch]:
    """Yield ``pieces`` in order, in passes of at most ``batch_tokens`` padded tokens.

    After a GPU ran out of memory, the batches are smaller (:func:`devices.batch_scale`).
    A pass that runs long prints its progress
    (:class:`~labinacan.progress.Progress`).

    Args:
        runner: Model runner used to tokenize and encode each batch.
        pieces: Document or window pieces to group into forward passes.
        batch_tokens: Maximum padded token count per forward pass.

    Yields:
        One batch for each forward pass.

    Examples:
        >>> list(batches(None, []))
        []
    """
    from labinacan.progress import Progress

    from openinterpretability.harness.runtime.devices import batch_scale

    if not pieces:
        return
    every = runner.tokenizer([p.text for p in pieces], return_tensors="pt", padding=True)
    lengths = every.get("attention_mask", torch.ones_like(every["input_ids"])).sum(1).tolist()
    start = 0
    progress = Progress("pieces", len(pieces))
    for size in plan_batches(lengths, max(1, batch_tokens // batch_scale())):
        progress.step(size)
        batch = list(pieces[start : start + size])
        start += size
        encoded = runner.encode([p.text for p in batch])
        ids = encoded["input_ids"].cpu()
        mask = encoded.get("attention_mask", torch.ones_like(encoded["input_ids"])).bool().cpu()
        # Count only each piece's fresh tail: real tokens at or after it ≤ fresh.
        fresh = torch.tensor([p.fresh or ids.shape[1] for p in batch]).unsqueeze(1)
        counted = mask & (mask.flip(1).cumsum(1).flip(1) <= fresh)
        positions = torch.arange(ids.shape[1]).expand_as(ids)
        yield Batch(batch, encoded, ids, mask, counted, positions)


def layer_chunks(
    runner: NeuronHookRunner, pieces: Sequence[Piece], layer: int, batch_tokens: int
) -> Iterator[Chunk]:
    """Run the model over ``pieces`` and yield ``layer``'s activations batch by batch.

    Args:
        runner: Model runner executing forward passes.
        pieces: Document or window pieces to pass through the model.
        layer: Zero-based transformer layer index whose MLP activations to capture.
        batch_tokens: Maximum padded token count per forward pass.

    Yields:
        One chunk for each forward pass.

    Examples:
        >>> list(layer_chunks(None, [], layer=0, batch_tokens=8))
        []
    """
    for batch in batches(runner, pieces, batch_tokens):
        cache = runner.layer_activations(batch.encoded, [layer])
        yield Chunk(
            pieces=batch.pieces,
            lengths=batch.mask.sum(1).tolist(),
            ids=batch.ids[batch.mask],
            positions=batch.positions[batch.mask],
            counted=batch.counted[batch.mask],
            acts=cache[layer].cpu()[batch.mask],
        )


def scan_chunks(
    runner: NeuronHookRunner,
    pieces: Sequence[Piece],
    layer: int,
    batch_tokens: int = BATCH_TOKENS,
    cache: LayerCache | None = None,
) -> Iterator[Chunk]:
    """Yield ``layer``'s chunks, replayed from ``cache`` if it holds them.

    Otherwise they come from the model, and are stored in ``cache``.

    Args:
        runner: Model runner executing forward passes when ``cache`` misses.
        pieces: Document or window pieces to scan.
        layer: Zero-based transformer layer index to capture or replay.
        batch_tokens: Maximum padded token count per forward pass.
        cache: Optional layer activation cache to read from and write to.

    Returns:
        The chunks, in scan order.
    """
    chunks = forward_chunks(runner, pieces, layer, batch_tokens)  # on the ANE if it can
    return chunks if cache is None else cache.through(runner, layer, pieces, batch_tokens, chunks)


def scan_neuron(
    runner: NeuronHookRunner,
    texts: Sequence[str],
    layer: int,
    neuron_idx: int,
    pole: Pole,
    *,
    k: int = 20,
    batch_tokens: int = BATCH_TOKENS,
    n_correlated: int = 10,
    min_count: int = 3,
    window_tokens: int | None = None,
    stride: int | None = None,
    cache: LayerCache | None = None,
    opposite_k: int = 5,
    taggers: Sequence[Tagger] = (),
) -> ScanResult:
    """Scan ``texts`` for one neuron pole, and for its other pole.

    The other pole gets its top ``opposite_k`` examples and histogram. That is free,
    because the pass reads the whole activation. With ``cache``, replay the layer's stored
    activations if it holds this scan, and store them if not. Each of ``taggers`` labels
    the counted tokens, and its confound joins the profile's.

    Args:
        runner: Model runner holding the model and tokenizer.
        texts: Corpus documents to scan.
        layer: Zero-based transformer layer index containing the neuron.
        neuron_idx: Zero-based MLP neuron index within ``layer``.
        pole: Target pole (``"positive"`` or ``"negative"``) to scan.
        k: Maximum number of top non-overlapping examples for ``pole``.
        batch_tokens: Maximum padded token count per forward pass.
        n_correlated: Number of co-activating partner poles to return.
        min_count: Minimum token count required for confound statistics.
        window_tokens: Maximum tokens per sliding window, or ``None`` for whole documents.
        stride: Step size between window starts, or ``None`` for half a window.
        cache: Optional layer activation cache to reuse across neuron scans.
        opposite_k: Maximum number of top examples to record for the opposite pole.
        taggers: Token taggers that add labels and confound entries during the pass.

    Returns:
        What the scan found.

    Raises:
        ValueError: ``runner`` has no tokenizer.
    """
    if runner.tokenizer is None:
        raise ValueError("scan_neuron requires a tokenizer")
    other: Pole = "negative" if pole == "positive" else "positive"
    pieces = list(cut_pieces(runner.tokenizer, texts, window_tokens, stride))

    def run():
        """Run one full pass with fresh accumulators so a torch retry starts clean."""
        labels = LabelPass(runner.tokenizer, texts, taggers)
        poles = (pole, other)
        return labels, _pole_pass(
            runner, pieces, layer, neuron_idx, poles, batch_tokens, cache, labels
        )

    labels, scan = with_ane_fallback(runner, run)
    tops = (scan.top, scan.other_top)
    rescore_scan(
        runner, pieces, layer, neuron_idx, (pole, other), tops, (k, opposite_k), batch_tokens
    )
    read, read_other = (_reader(runner, layer, neuron_idx, p) for p in (pole, other))
    tokens = labels.tokens
    examples, values, floor = settle(runner, read, scan.values, scan.first, scan.top, k, tokens)
    weak = weak_band_sample(scan.top, runner.tokenizer, examples, floor)
    other_examples, other_values, other_floor = settle(
        runner, read_other, scan.other_values, scan.first, scan.other_top, opposite_k, tokens
    )
    # "Active" for co-activation uses the protocol's own definition for the target.
    active = ReviewPolicy().activation_threshold * max(values, default=0.0)
    confounds = labels.finalize(scan.confounds.finalize(runner.tokenizer, min_count), values)
    return ScanResult(
        examples=examples,
        values=values,
        correlated=_partners(scan, neuron_idx, active, n_correlated, runner),
        confounds=confounds,
        windows=len(pieces),
        opposite=OppositeScan(other, other_examples, other_values, other_floor),
        first_token_floor=floor,
        weak_examples=weak,
    )


def _partners(scan, neuron_idx: int, active: float, k: int, runner) -> list:
    """Return the pole's co-activating partners with their top tokens (#3240).

    Args:
        scan: Completed :class:`_PolePass` holding the partner search accumulator.
        neuron_idx: Zero-based target neuron index excluded from partners.
        active: Activation threshold above which the target pole counts as active.
        k: Maximum number of partner poles to return.
        runner: Model runner whose tokenizer decodes partner top tokens.
    """
    if active <= 0:
        return []
    return scan.partners.partners(neuron_idx, active, k=k, decode=runner.tokenizer.decode)


@dataclass
class _PolePass:
    """What one pass over the pieces gathers for a neuron's pole and its other pole."""

    partners: PartnerSearch
    confounds: ConfoundAccumulator = field(default_factory=ConfoundAccumulator)
    top: TopExamples = field(default_factory=TopExamples)
    other_top: TopExamples = field(default_factory=TopExamples)
    values: list[float] = field(default_factory=list)
    other_values: list[float] = field(default_factory=list)
    first: list[bool] = field(default_factory=list)


def _pole_pass(runner, pieces, layer: int, neuron_idx: int, poles, batch_tokens, cache, labels):
    """Stream chunks over ``pieces`` and fill accumulators for both neuron poles.

    Args:
        runner: Model runner executing forward passes.
        pieces: Document or window pieces to scan.
        layer: Zero-based transformer layer index.
        neuron_idx: Zero-based MLP neuron index within ``layer``.
        poles: Pair ``(target_pole, opposite_pole)`` to measure in one pass.
        batch_tokens: Maximum padded token count per forward pass.
        cache: Optional layer activation cache.
        labels: Token-label pass updated on each chunk.
    """
    pole, other = poles
    scan = _PolePass(PartnerSearch(runner.mlp_width(layer)))
    for chunk in scan_chunks(runner, pieces, layer, batch_tokens, cache):
        acts = chunk.acts.float()  # [n, d_mlp]
        strengths = pole_strength(acts[:, neuron_idx], pole)
        counted = chunk.counted
        scan.partners.update(strengths[counted], acts[counted], chunk.ids[counted])
        scan.confounds.update(chunk.ids[counted], chunk.positions[counted], strengths[counted])
        labels.update_chunk(chunk, strengths)
        scan.values.extend(strengths[counted].tolist())
        scan.first.extend(chunk.first[counted].tolist())
        scan.top.update_chunk(chunk, strengths)
        other_strengths = pole_strength(acts[:, neuron_idx], other)
        scan.other_values.extend(other_strengths[counted].tolist())
        scan.other_top.update_chunk(chunk, other_strengths)
    return scan


def _reader(runner, layer: int, neuron_idx: int, pole: Pole) -> Strengths:
    """Build a :class:`NeuronReader` for first-position floor checks on one pole.

    Args:
        runner: Model runner holding the model weights.
        layer: Zero-based transformer layer index.
        neuron_idx: Zero-based MLP neuron index within ``layer``.
        pole: Target pole (``"positive"`` or ``"negative"``).
    """
    from openinterpretability.harness.scanning.first_position import NeuronReader

    return NeuronReader(runner, layer, neuron_idx, pole)


def top_activating_examples(
    runner: NeuronHookRunner,
    texts: Sequence[str],
    layer: int,
    neuron_idx: int,
    pole: Pole,
    *,
    k: int = 20,
    batch_tokens: int = BATCH_TOKENS,
) -> tuple[list[ActivatingExample], list[float]]:
    """Scan ``texts`` and return the ``k`` strongest snippets and every token's strength.

    A thin wrapper over :func:`scan_neuron`, which also gathers correlated neurons and
    the confound profile.

    Args:
        runner: Model runner holding the model and tokenizer.
        texts: Corpus documents to scan.
        layer: Zero-based transformer layer index containing the neuron.
        neuron_idx: Zero-based MLP neuron index within ``layer``.
        pole: Target pole (``"positive"`` or ``"negative"``) to scan.
        k: Maximum number of top non-overlapping examples to return.
        batch_tokens: Maximum padded token count per forward pass.

    Returns:
        The examples, and the strength of each counted token.
    """
    result = scan_neuron(runner, texts, layer, neuron_idx, pole, k=k, batch_tokens=batch_tokens)
    return result.examples, result.values
