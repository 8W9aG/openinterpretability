"""Sister neurons: the poles of another model whose activity tracks a pole's.

Both models read the same corpus. They are compared where both have just read the same
text: at *shared boundaries*. These are character offsets where a token ends in both
models' tokenizations. Models that share a tokenizer share every boundary. Across
tokenizers (GPT-2 and Qwen2.5), most word ends are shared. Both models are causal, so
each sees exactly the same text up to a shared boundary. So a pole of one and a pole of
the other give two series over the same positions.

Their Pearson correlation says how far they fire together. Take a pole whose best match
correlates strongly, and is in turn that match's best partner in the first model (a
*mutual* best match). It is a candidate for the same feature in both models. Gurnee et
al. (2024, "Universal Neurons in GPT2 Language Models") match neurons across seeds this
way.

Each series is a pole strength (:func:`~openinterpretability.harness.hooks.pole_strength`), so a
neuron's two poles are matched separately. A text's first token is left out. Attention
there sees only the token itself, and many units take extreme values on it that would
dominate the correlation.

``rotated`` puts a match in context. It is the best correlation that the pole reaches
with any unit of a Haar-random rotation of the match's layer.
(``docs/analyses/null-calibration.md`` rotates a basis in the same way.) That is the same
number of candidates, mixing the same activations, but not the model's own neurons. A
sister well above it is a fact about the other model's neuron basis, not only about what
the layer can represent.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass

import torch

from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.readouts.sister_math import (  # noqa: F401 - re-exported
    POLES,
    ROTATION_CACHE_ENV,
    ROTATION_SEEDS,
    Correlations,
    Match,
    Unit,
    _cache_base,
    _seed,
    _unit,
    pole_columns,
    rotation,
    rotation_cache,
)
from openinterpretability.harness.scanning.scan import BATCH_TOKENS, plan_batches


@dataclass(frozen=True)
class Tokens:
    """One text as one model reads it: token ids, and where each token ends.

    ``ends`` is the character offset that each token ends at. It is -1 for a token that
    covers no characters, such as a special token.
    """

    ids: list[int]
    ends: list[int]


def _context(runner: NeuronHookRunner) -> int | None:
    """Return the model's maximum context length from its config, or ``None``.

    Args:
        runner: Model runner whose config may expose ``n_positions`` or
            ``max_position_embeddings``.
    """
    config = getattr(runner.model, "config", None)
    return getattr(config, "n_positions", None) or getattr(config, "max_position_embeddings", None)


def tokenize(runner: NeuronHookRunner, text: str) -> Tokens:
    """Return ``text`` as ``runner`` reads it, cut at the model's context length.

    Args:
        runner: Model runner providing the tokenizer and model context limit.
        text: Input document string to tokenize with character offsets.

    Returns:
        :class:`Tokens` holding token IDs and character end offsets up to the model context.

    Examples:
        >>> from types import SimpleNamespace
        >>> tok = lambda t, **kw: {
        ...     "input_ids": [1, 2, 3], "offset_mapping": [(0, 2), (2, 4), (4, 6)]
        ... }
        >>> runner = SimpleNamespace(
        ...     tokenizer=tok, model=SimpleNamespace(config=SimpleNamespace(n_positions=2))
        ... )
        >>> tokenize(runner, "abcdef")
        Tokens(ids=[1, 2], ends=[2, 4])
    """
    enc = runner.tokenizer(text, return_offsets_mapping=True)
    ends = [end if end > start else -1 for start, end in enc["offset_mapping"]]
    limit = _context(runner)
    return Tokens(list(enc["input_ids"])[:limit], ends[:limit])


def shared_boundaries(a: Sequence[int], b: Sequence[int]) -> tuple[list[int], list[int]]:
    """Return the positions in two tokenizations where both have just read the same text.

    ``a`` and ``b`` are token end offsets. The positions are tokens that end at the same
    character. Where several tokens end at one character, the last counts. Each text's
    first token is left out.

    Args:
        a: Character end offsets for each token in the first tokenization.
        b: Character end offsets for each token in the second tokenization.

    Returns:
        Tuple ``(positions_a, positions_b)`` of aligned non-initial token indices.

    Examples:
        >>> shared_boundaries([2, 5, 9], [2, 4, 9])
        ([2], [2])
    """
    last_a = {end: i for i, end in enumerate(a) if end >= 0 and i > 0}
    last_b = {end: i for i, end in enumerate(b) if end >= 0 and i > 0}
    shared = sorted(last_a.keys() & last_b.keys())
    return [last_a[e] for e in shared], [last_b[e] for e in shared]


def paired_rows(
    a: NeuronHookRunner,
    b: NeuronHookRunner,
    texts: Sequence[str],
    layers_a: Iterable[int],
    layers_b: Iterable[int],
    batch_tokens: int = BATCH_TOKENS,
) -> Iterator[tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]]:
    """Yield both models' activations ``{layer: [n, width]}``, row for row.

    The rows are the shared boundaries of each group of documents. Each document is one
    forward pass of each model.

    Args:
        a: First model runner (source model).
        b: Second model runner (comparison model).
        texts: Corpus documents read by both models.
        layers_a: Layer indices to capture from model ``a``.
        layers_b: Layer indices to capture from model ``b``.
        batch_tokens: Maximum padded token count per forward pass.

    Yields:
        Pairs ``(acts_a, acts_b)`` mapping each requested layer to ``[n, width]`` float
        activations at shared token boundaries.
    """
    docs = [(tokenize(a, t), tokenize(b, t)) for t in texts]
    docs = [(x, y) for x, y in docs if x.ids and y.ids]
    lengths = [max(len(x.ids), len(y.ids)) for x, y in docs]
    layers_a, layers_b, start = sorted(set(layers_a)), sorted(set(layers_b)), 0
    for size in plan_batches(lengths, batch_tokens):
        group, start = docs[start : start + size], start + size
        pairs = [shared_boundaries(x.ends, y.ends) for x, y in group]
        yield (
            _gather(a, [x.ids for x, _ in group], [p[0] for p in pairs], layers_a),
            _gather(b, [y.ids for _, y in group], [p[1] for p in pairs], layers_b),
        )


def _gather(runner: NeuronHookRunner, seqs, positions, layers) -> dict[int, torch.Tensor]:
    """Run ``seqs`` (right-padded) and take ``layers``' activations at ``positions``.

    Args:
        runner: Model runner executing the batched forward pass.
        seqs: Token ID sequences for the documents in this batch.
        positions: Per-document token indices to extract from each layer.
        layers: Sorted transformer layer indices to capture.
    """
    width = max(map(len, seqs))
    pad = getattr(runner.tokenizer, "pad_token_id", None) or 0
    ids = torch.tensor([s + [pad] * (width - len(s)) for s in seqs])
    mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs])
    _, cache = runner.run_with_cache({"input_ids": ids, "attention_mask": mask}, layers)
    rows = [(row, p) for row, pos in enumerate(positions) for p in pos]
    index = torch.tensor(rows, dtype=torch.long).reshape(-1, 2).to(runner.device)
    return {layer: cache[layer][index[:, 0], index[:, 1]].float() for layer in layers}


def _source_rows(
    rows: dict[int, torch.Tensor],
    units: Sequence[Unit],
    directions: Sequence[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Return ``[n, len(units)]`` strengths of ``units``.

    With ``directions``, a unit ``(layer, j, pole)`` is the superposition whose unit
    vector is ``directions[j]``, and its strength is ``max(0, ŵ · a)`` (#4439).

    Args:
        rows: Mapping from layer index to captured activation matrix ``[n, width]``.
        units: Source ``(layer, neuron_idx, pole)`` tuples to read.
        directions: Optional superposition unit vectors indexed by ``neuron_idx``.
    """
    cols = []
    for layer, idx, pole in units:
        if directions is not None:
            cols.append((rows[layer].float() @ directions[idx].to(rows[layer].device)).clamp(min=0))
            continue
        act = rows[layer][:, idx]
        cols.append(act.clamp(min=0) if pole == "positive" else (-act).clamp(min=0))
    return torch.stack(cols, dim=1)


def _top(corr: Correlations, keys: Iterable[int], widths: dict[int, int], k: int):
    """Return each source's ``k`` best target units over ``keys``, by Pearson.

    Args:
        corr: Streaming correlation accumulator populated across batches.
        keys: Target layer indices to rank across.
        widths: Mapping from each target layer index to its MLP width.
        k: Maximum number of top target matches to keep per source.
    """
    best: list[list[Match]] = [[] for _ in range(corr.sx.shape[0])]
    for key in keys:
        r = corr.pearson(key)
        values, cols = r.topk(min(k, r.shape[1]))
        for i in range(r.shape[0]):
            vs, cs = values[i].tolist(), cols[i].tolist()
            for value, col in zip(vs, cs, strict=True):  # pragma: no mutate, equivalent: same len
                layer, idx, pole = _unit(key, col, widths[key])
                best[i].append(Match(layer, idx, pole, value))
    return [sorted(m, key=lambda m: -m.pearson)[:k] for m in best]


@dataclass(frozen=True)
class Sisters:
    """One source pole's best matches in the other model.

    ``back`` is each match's own best partner back in the source model. ``rotated`` is the
    rotated-basis reference, measured or, when ``estimate`` is set, estimated (#8284).
    """

    matches: list[Match]
    back: list[Match]  # per match: its best partner among the source model's units
    rotated: float  # best Pearson with a unit of a rotated basis of matches[0]'s layer
    estimate: bool = False  # True: from the formula (harness/sister_reference.py), no rotation


def find_sisters(
    source: NeuronHookRunner,
    other: NeuronHookRunner,
    units: Sequence[Unit],
    texts: Sequence[str],
    *,
    other_name: str,
    k: int = 5,
    batch_tokens: int = BATCH_TOKENS,
    progress=None,
    directions: Sequence[torch.Tensor] | None = None,
    seed: str = "current",
) -> tuple[dict[Unit, Sisters], int]:
    """Return each of ``units`` (in ``source``) with its sisters in ``other``, over ``texts``.

    Also returns how many token positions were paired. There are two passes over the
    corpus. The first finds each unit's ``k`` best poles over all of ``other``'s layers.
    The second finds each of those poles' best partner over all of ``source``'s layers,
    and the rotated reference.

    With ``directions``, each unit ``(layer, j, pole)`` is a superposition: the unit
    vector ``directions[j]`` over that layer's MLP hidden activations (#4439).

    ``seed`` names the rotations' seed in :data:`ROTATION_SEEDS`. Use ``legacy`` to search
    a row with ``rotation_seed: legacy`` again (#9040).

    Args:
        source: Source model runner containing ``units``.
        other: Comparison model runner searched for sister poles.
        units: Source ``(layer, neuron_idx, pole)`` tuples to match.
        texts: Corpus documents read by both models.
        other_name: Canonical name of ``other`` used to seed rotated baselines.
        k: Number of top candidate matches to record per source unit.
        batch_tokens: Maximum padded token count per forward pass.
        progress: Optional callback ``(stage, paired_tokens)`` reporting progress.
        directions: Optional superposition unit vectors for ``units``.
        seed: Key into :data:`ROTATION_SEEDS` selecting the rotation seed prefix.

    Returns:
        Tuple ``(sisters_by_unit, paired_tokens)`` mapping each source unit to its
        :class:`Sisters` result alongside the total paired token count.
    """
    units = list(dict.fromkeys(units))
    pair = _Pair(source, other, texts, batch_tokens, progress)
    matches = _forward(pair, units, k, directions)
    back_of, rotated, tokens = _backward(pair, units, matches, other_name, directions, seed)
    out = {}
    for i, unit in enumerate(units):
        back = [back_of[(m.layer, m.neuron_idx, m.pole)] for m in matches[i]]
        out[unit] = Sisters(matches[i], back, rotated[i])
    return out, tokens


@dataclass(frozen=True)
class _Pair:
    """Shared state and corpus iteration helpers for one two-pass sister search."""

    source: NeuronHookRunner
    other: NeuronHookRunner
    texts: Sequence[str]
    batch_tokens: int
    progress: Callable[[str, int], None] | None

    def tick(self, stage: str, n: int) -> None:
        """Report progress for ``stage`` if a callback was given.

        Args:
            stage: Stage name.
            n: Paired token count so far.
        """
        if self.progress is not None:
            self.progress(stage, n)

    def rows(self, source_layers: Iterable[int], other_layers: Iterable[int]):
        """Yield paired activation dicts for the requested layers of both models.

        Args:
            source_layers: Layer indices to capture from ``self.source``.
            other_layers: Layer indices to capture from ``self.other``.
        """
        return paired_rows(
            self.source, self.other, self.texts, source_layers, other_layers, self.batch_tokens
        )

    @staticmethod
    def widths(runner: NeuronHookRunner) -> dict[int, int]:
        """Return each layer's MLP width for ``runner``.

        Args:
            runner: Model runner providing ``n_layers`` and ``mlp_width``.
        """
        return {layer: runner.mlp_width(layer) for layer in range(runner.n_layers)}


def _forward(pair: _Pair, units: Sequence[Unit], k: int, directions=None) -> list[list[Match]]:
    """Run pass 1: find each unit's ``k`` best poles over every layer of the other model.

    Args:
        pair: Model-pair context supplying paired corpus rows.
        units: Deduplicated source units to match.
        k: Number of top matches to keep per source unit.
        directions: Optional superposition unit vectors for ``units``.
    """
    every = range(pair.other.n_layers)
    corr = Correlations(len(units))
    for src, oth in pair.rows({layer for layer, _, _ in units}, every):
        x = _source_rows(src, units, directions)
        corr.add_sources(x)
        for layer, acts in oth.items():
            corr.add_targets(layer, x.to(acts.device), pole_columns(acts))
        pair.tick("forward", corr.n)
    return _top(corr, every, _Pair.widths(pair.other), k)


def _backward(
    pair: _Pair,
    units: Sequence[Unit],
    matches: list[list[Match]],
    name: str,
    directions,
    seed: str,
):
    """Run pass 2, and return its three results.

    The first is each match's best pole over every source layer (``{unit: Match}``). The
    second is each unit's rotated reference at its top match's layer (``{unit index: r}``).
    The third is how many positions were paired.

    Args:
        pair: Model-pair context supplying paired corpus rows.
        units: Deduplicated source units from pass 1.
        matches: Top ``k`` candidate matches per source unit from pass 1.
        name: Canonical name of ``pair.other`` used to seed rotated baselines.
        directions: Optional superposition unit vectors for ``units``.
        seed: Key into :data:`ROTATION_SEEDS` selecting the rotation seed prefix.
    """
    found = list(dict.fromkeys((m.layer, m.neuron_idx, m.pole) for ms in matches for m in ms))
    by_layer: dict[int, list[int]] = {}
    for i, ms in enumerate(matches):  # k >= 1, so every unit has a match
        by_layer.setdefault(ms[0].layer, []).append(i)
    widths = _Pair.widths(pair.other)
    device = pair.other.device
    turns = {layer: rotation(name, layer, widths[layer], seed).to(device) for layer in by_layer}
    back = Correlations(len(found))
    rotated = {layer: Correlations(len(idx)) for layer, idx in by_layer.items()}
    every = range(pair.source.n_layers)
    other_layers = {layer for layer, _, _ in found} | set(by_layer)
    for src, oth in pair.rows(every, other_layers):
        x = _source_rows(oth, found)
        back.add_sources(x)
        for layer, acts in src.items():
            back.add_targets(layer, x.to(acts.device), pole_columns(acts))
        own = _source_rows(src, units, directions)
        for layer, idx in by_layer.items():
            xs = own[:, idx]
            rotated[layer].add_sources(xs)
            rotated[layer].add_targets(
                layer, xs.to(device), pole_columns(oth[layer] @ turns[layer])
            )
        pair.tick("backward", back.n)
    src_widths = _Pair.widths(pair.source)
    best = _top(back, every, src_widths, 1)  # pragma: no mutate, only m[0] is read
    reference = {}
    for layer, idx in by_layer.items():
        r = rotated[layer].pearson(layer).amax(dim=1)
        pairs = zip(idx, r.tolist(), strict=True)  # pragma: no mutate, equivalent: same len
        reference.update({i: float(v) for i, v in pairs})
    matched = zip(found, best, strict=True)  # pragma: no mutate, equivalent: same len
    return {unit: m[0] for unit, m in matched}, reference, back.n
