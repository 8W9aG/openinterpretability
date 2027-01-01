"""Scanning and patching one attention head.

A head's strength is ``|W_O (z_t − z̄)|`` (see :mod:`openinterpretability.harness.units`). So the
scan makes two passes over the corpus. The first averages the head's output z over every
counted token to get z̄. The second measures strengths against it. Each pass stops at the
head's layer. Both count the same tokens as a neuron scan (see :mod:`scan`). So the top
examples, histogram and confound profile mean the same for both kinds of unit.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial

import torch

from openinterpretability.core.profiles import OVLens
from openinterpretability.core.schemas import ActivatingExample, HeadIdentifier, HeadProfile
from openinterpretability.harness.hooks import Inputs, NeuronHookRunner
from openinterpretability.harness.patching.patcher import Effect, Positions
from openinterpretability.harness.readouts.head_clusters import head_clusters
from openinterpretability.harness.readouts.ov_lens import ov_lens
from openinterpretability.harness.scanning.annotations import Tagger
from openinterpretability.harness.scanning.confounds import ConfoundAccumulator
from openinterpretability.harness.scanning.scan import (
    BATCH_TOKENS,
    LabelPass,
    ScanResult,
    TopExamples,
    batches,
    cut_pieces,
    settle,
)
from openinterpretability.harness.scanning.weak_band import weak_band_sample
from openinterpretability.harness.units import HeadUnit, above_floor, head_strength


@dataclass
class HeadScanResult(ScanResult):
    """A head's scan result, with its :class:`HeadProfile`."""

    profile: HeadProfile | None = None


@torch.no_grad()
def pattern_scores(
    runner: NeuronHookRunner, layer: int, head: int, *, sequences: int, length: int, seed: int
) -> dict[str, float]:
    """Previous-token, duplicate-token and induction scores on repeated random tokens.

    Args:
        runner: Model hook runner with eager attention enabled.
        layer: Zero-based transformer layer containing the head.
        head: Zero-based attention head index within ``layer``.
        sequences: Number of synthetic repeated-token sequences to average over.
        length: Length of one half-sequence before concatenation with itself.
        seed: Random seed for generating the synthetic token ids.

    Returns:
        Dictionary with ``previous_token_score``, ``duplicate_token_score``, and
        ``induction_score``.

    Examples:
        >>> from types import SimpleNamespace
        >>> emb = SimpleNamespace(num_embeddings=10)
        >>> att = torch.zeros(1, 1, 4, 4)
        >>> att[0, 0, torch.arange(1, 4), torch.arange(0, 3)] = 1.0
        >>> runner = SimpleNamespace(
        ...     model=SimpleNamespace(get_input_embeddings=lambda: emb),
        ...     attention_patterns=lambda ids, layer: att,
        ... )
        >>> pattern_scores(runner, layer=0, head=0, sequences=1, length=2, seed=0)
        {'previous_token_score': 1.0, 'duplicate_token_score': 0.0, 'induction_score': 1.0}
    """
    vocab = runner.model.get_input_embeddings().num_embeddings
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (sequences, length), generator=generator)
    att = runner.attention_patterns(torch.cat([ids, ids], 1), layer)[:, head].float().cpu()
    query = torch.arange(1, 2 * length)
    second = torch.arange(length, 2 * length)
    return {
        "previous_token_score": float(att[:, query, query - 1].mean()),
        "duplicate_token_score": float(att[:, second, second - length].mean()),
        "induction_score": float(att[:, second, second - length + 1].mean()),
    }


@torch.no_grad()
def peak_attention(
    runner: NeuronHookRunner, example: ActivatingExample, layer: int, head: int, k: int = 3
) -> ActivatingExample:
    """``example`` with the ``k`` tokens its peak token attends to most.

    Args:
        runner: Model hook runner with eager attention enabled.
        example: Activating example whose peak token attention to inspect.
        layer: Zero-based transformer layer containing the head.
        head: Zero-based attention head index within ``layer``.
        k: Maximum number of attended source token positions to record.

    Returns:
        Copy of ``example`` populated with ``attends_to`` indices and ``attention_weights``.

    Examples:
        >>> from types import SimpleNamespace
        >>> ex = ActivatingExample(
        ...     text="a b c", tokens=["a", "b", "c"], activations=[0.1, 0.2, 2.0],
        ...     max_activation=2.0, max_token_index=2,
        ... )
        >>> att = torch.tensor([[[[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.2, 0.7, 0.1]]]])
        >>> runner = SimpleNamespace(attention_patterns=lambda text, layer: att)
        >>> out = peak_attention(runner, ex, layer=0, head=0, k=2)
        >>> (out.attends_to, out.attention_weights)
        ([1, 0], [0.7, 0.2])
    """
    att = runner.attention_patterns(example.text, layer)[0, head, example.max_token_index]
    top = att[: example.max_token_index + 1].float().topk(min(k, example.max_token_index + 1))
    return example.model_copy(
        update={
            "attends_to": top.indices.tolist(),
            "attention_weights": [min(1.0, round(float(w), 4)) for w in top.values],
        }
    )


def scan_head(
    runner: NeuronHookRunner,
    texts: Sequence[str],
    ident: HeadIdentifier,
    *,
    k: int = 20,
    batch_tokens: int = BATCH_TOKENS,
    min_count: int = 3,
    window_tokens: int | None = None,
    stride: int | None = None,
    pattern_sequences: int = 16,
    pattern_length: int = 32,
    pattern_seed: int = 0,
    taggers: Sequence[Tagger] = (),
) -> HeadScanResult:
    """Scan one head: its top examples, strengths, confounds and :class:`HeadProfile`.

    The profile has the head's OV lens and the clusters of its top pairs (#8936).

    Each of ``taggers`` labels the counted tokens, and its confound joins the profile's.

    Needs eager attention (``attn_implementation="eager"``) for the attention patterns.

    Args:
        runner: Model hook runner with a tokenizer and eager attention enabled.
        texts: Corpus texts to window and scan.
        ident: Identifier selecting the target layer and attention head.
        k: Number of top activating examples to keep.
        batch_tokens: Token budget per forward pass batch.
        min_count: Minimum token occurrences required to include a confound entry.
        window_tokens: Optional window length in tokens, or ``None`` for full texts.
        stride: Token step between consecutive windows, or ``None`` for default overlap.
        pattern_sequences: Synthetic repeated sequences used for attention pattern scores.
        pattern_length: Half-sequence length used for attention pattern scores.
        pattern_seed: Random seed used to sample synthetic pattern sequences.
        taggers: Optional token taggers whose label confounds join the scan profile.

    Returns:
        :class:`HeadScanResult` containing top examples, values, confounds, and head profile.

    Raises:
        ValueError: When ``runner`` has no tokenizer.
    """
    if runner.tokenizer is None:
        raise ValueError("scan_head requires a tokenizer")
    layer, head = ident.layer, ident.head_idx
    pieces = list(cut_pieces(runner.tokenizer, texts, window_tokens, stride))
    # Measure mean output first, then median raw strength, before collecting above-floor values.
    mean, count = _mean_output(runner, pieces, layer, head, batch_tokens)
    floor = _strength_floor(runner, pieces, ident, mean, batch_tokens)
    confounds = ConfoundAccumulator()
    labels = LabelPass(runner.tokenizer, texts, taggers)
    top = TopExamples()
    values: list[float] = []
    first: list[bool] = []
    for batch in batches(runner, pieces, batch_tokens):
        z = runner.head_outputs(batch.encoded, layer)[..., head, :]
        strengths = above_floor(head_strength(runner, ident, z, mean), floor).cpu()
        counted = batch.counted
        confounds.update(batch.ids[counted], batch.positions[counted], strengths[counted])
        labels.update(batch, strengths)
        values.extend(strengths[counted].tolist())
        first.extend(batch.first[counted].tolist())
        top.update(batch, strengths)
    unit = HeadUnit(ident, tuple(mean), floor=floor)
    read = partial(unit.strengths, runner)
    examples, values, first_floor = settle(runner, read, values, first, top, k, labels.tokens)

    patterns = (pattern_sequences, pattern_length, pattern_seed)
    profile = _head_profile(runner, layer, head, mean, count, *patterns)
    examples = [peak_attention(runner, e, layer, head) for e in examples]
    profile = profile.model_copy(update=_from_examples(runner, layer, head, examples, floor))
    return HeadScanResult(
        examples=examples,
        values=values,
        correlated=[],
        confounds=labels.finalize(confounds.finalize(runner.tokenizer, min_count), values),
        windows=len(pieces),
        first_token_floor=first_floor,
        weak_examples=weak_band_sample(top, runner.tokenizer, examples, first_floor),
        profile=profile,
    )


def _from_examples(runner, layer: int, head: int, examples, floor) -> dict:
    """The profile's fields that the top examples give: the floor, OV lens and clusters.

    Args:
        runner: The model.
        layer: The head's layer.
        head: The head's index.
        examples: The head's top examples, with their peak attention.
        floor: The head's strength floor.
    """
    return {
        "strength_floor": floor,
        "ov_lens": _ov_lens(runner, layer, head, examples),
        "clusters": head_clusters(runner, layer, head, examples),
    }


def _mean_output(runner, pieces, layer: int, head: int, batch_tokens: int):
    """The head's mean output over every counted token (one pass), and how many there were.

    Args:
        runner: Model hook runner.
        pieces: Windowed corpus pieces to scan.
        layer: Zero-based transformer layer containing the head.
        head: Zero-based attention head index within ``layer``.
        batch_tokens: Token budget per forward pass batch.
    """
    total, count = None, 0
    for batch in batches(runner, pieces, batch_tokens):
        z = runner.head_outputs(batch.encoded, layer)[..., head, :].float().cpu()
        chunk = z[batch.counted].sum(0)
        total = chunk if total is None else total + chunk
        count += int(batch.counted.sum())
    if not count:
        raise ValueError("the corpus has no tokens to scan")
    return [round(float(v), 6) for v in total / count], count


def _strength_floor(runner, pieces, ident, mean, batch_tokens: int) -> float:
    """The median of the head's raw strength over every counted token (protocol 0.10).

    A second pass, since the strength needs z̄ from the first. A head's norm never goes near
    zero, so its strength is measured above this floor (``HeadProfile.strength_floor``).

    Args:
        runner: Model hook runner.
        pieces: Windowed corpus pieces to scan.
        ident: Identifier selecting the target layer and attention head.
        mean: Mean head output vector from the first pass.
        batch_tokens: Token budget per forward pass batch.
    """
    values = []
    for batch in batches(runner, pieces, batch_tokens):
        z = runner.head_outputs(batch.encoded, ident.layer)[..., ident.head_idx, :]
        values.append(head_strength(runner, ident, z, mean).cpu()[batch.counted])
    return round(float(torch.cat(values).float().median()), 6)


def _head_profile(runner, layer, head, mean, count, sequences, length, seed) -> HeadProfile:
    """Build a :class:`HeadProfile` from the head's mean output and pattern scores.

    Args:
        runner: Model hook runner with eager attention enabled.
        layer: Zero-based transformer layer containing the head.
        head: Zero-based attention head index within ``layer``.
        mean: Mean head output vector over counted corpus tokens.
        count: Total counted tokens used to estimate ``mean``.
        sequences: Number of synthetic repeated sequences for pattern scoring.
        length: Half-sequence length for synthetic pattern scoring.
        seed: Random seed for synthetic pattern scoring.
    """
    scores = pattern_scores(runner, layer, head, sequences=sequences, length=length, seed=seed)
    return HeadProfile(
        mean_output=mean,
        mean_tokens=count,
        **{name: round(min(1.0, max(0.0, v)), 6) for name, v in scores.items()},
        pattern_sequences=sequences,
        pattern_length=length,
        pattern_seed=seed,
    )


def _ov_lens(runner, layer: int, head: int, examples) -> OVLens | None:
    """The OV lens (#5062), mapping the token that each of the top 5 peaks attends to most.

    Args:
        runner: The model.
        layer: The head's layer.
        head: The head's index.
        examples: The top examples, with the tokens that their peaks attend to.

    Returns:
        The lens, or None when the model's attention weights aren't supported.
    """
    attended = [
        int(runner.encode(e.text)["input_ids"][0, e.attends_to[0]])
        for e in examples[:5]
        if e.attends_to
    ]
    try:
        return ov_lens(runner, layer, head, attended)
    except ValueError:
        return None


def head_write_norms(runner: NeuronHookRunner, layer: int, z: torch.Tensor) -> torch.Tensor:
    """``|W_O,h z_h|`` for every head h of ``z`` ``[..., n_heads, head_dim]``.

    Args:
        runner: Model hook runner supplying each head's output projection weights.
        layer: Zero-based transformer layer index.
        z: Per-head output tensor ``[..., n_heads, head_dim]``.

    Returns:
        Tensor ``[..., n_heads]`` containing each head's residual-stream write norm.

    Examples:
        >>> from types import SimpleNamespace
        >>> runner = SimpleNamespace(n_heads=2, head_output_weights=lambda layer, h: torch.eye(2))
        >>> head_write_norms(runner, 0, torch.tensor([[3.0, 4.0], [0.0, 2.0]])).tolist()
        [5.0, 2.0]
    """
    return torch.stack(
        [
            (z[..., h, :].float() @ runner.head_output_weights(layer, h).float().T).norm(dim=-1)
            for h in range(runner.n_heads)
        ],
        dim=-1,
    )


@torch.no_grad()
def patch_heads(
    runner: NeuronHookRunner,
    source: Inputs,
    target: Inputs,
    layer: int,
    heads: Sequence[int],
    *,
    effect: Effect,
    positions: Positions = "all",
    freeze_downstream: bool = False,
    direct_effect: bool = False,
    batch_size: int = 8,
) -> list[float]:
    """``effect`` of patching each head's output, one at a time, from source into target.

    The attention-head counterpart of :meth:`ActivationPatcher.patch_many`. Each head gets
    its own row of a batch. Later MLP outputs can be frozen against self-repair.

    Args:
        runner: Model hook runner.
        source: Source prompt providing the patched head outputs.
        target: Target prompt receiving each patched head output.
        layer: Zero-based transformer layer containing ``heads``.
        heads: Attention head indices to patch individually.
        effect: Callable scoring patched logits against clean target logits.
        positions: Token positions to patch, either ``"all"`` or ``"last"``.
        freeze_downstream: Whether to freeze later MLP outputs to prevent self-repair.
        direct_effect: Whether to also freeze later attention outputs, this layer's MLP
            output and the final norm's scale, so that only the direct effect is measured.
        batch_size: Maximum heads patched per forward batch.

    Returns:
        List of effect scores in the order of ``heads``.

    Raises:
        ValueError: When ``source`` or ``target`` has more than one prompt, or
            ``positions == "all"`` with mismatched prompt lengths.
    """
    from openinterpretability.harness.patching.downstream import target_pass
    from openinterpretability.harness.runtime.memory import stream_rows

    d = runner.head_dim(layer)
    z_src = runner.head_outputs(source, layer).flatten(-2)  # [1, seq, n_heads * d]
    target_enc = runner.encode(target)
    target_logits, _, held = target_pass(
        runner, target_enc, layer,
        freeze_downstream=freeze_downstream, direct_effect=direct_effect, after_attention=True,
    )  # fmt: skip
    if z_src.shape[0] != 1 or target_logits.shape[0] != 1:
        raise ValueError("patch_heads takes one source and one target prompt")
    if positions == "all" and z_src.shape[1] != target_logits.shape[1]:
        raise ValueError("source and target differ in length; use positions='last'")
    span = slice(None) if positions == "all" else slice(-1, None)
    batch_size = stream_rows(runner, target_logits.shape[1], batch_size, logits=True)

    effects: list[float] = []
    for start in range(0, len(heads), batch_size):
        chunk = list(heads[start : start + batch_size])
        batch = {k: v.repeat(len(chunk), *[1] * (v.dim() - 1)) for k, v in target_enc.items()}
        inject = _head_patch_hook(z_src, chunk, d, span)
        n = len(chunk)
        patched = held.run(runner, batch, head_interventions={layer: inject})
        effects += [effect(patched[row : row + 1], target_logits) for row in range(n)]
    return effects


def _head_patch_hook(z_src: torch.Tensor, chunk: list[int], d: int, span: slice):
    """Build a head intervention that patches each head in ``chunk`` into its batch row.

    Args:
        z_src: Flattened source head outputs ``[1, seq, n_heads * d]``.
        chunk: Head indices assigned to the batch rows.
        d: Width of one head's slice.
        span: Token position slice to overwrite.
    """

    def inject(z: torch.Tensor) -> torch.Tensor:
        """Clone ``z`` and overwrite each batch row's assigned head slice from ``z_src``.

        Args:
            z: Target concatenated head outputs ``[batch, seq, n_heads * d]``.
        """
        z = z.clone()
        for row, h in enumerate(chunk):
            cols = slice(h * d, (h + 1) * d)
            z[row, span, cols] = z_src[0, span, cols].to(
                z.dtype
            )  # pragma: no mutate, equivalent: slice assignment casts to z.dtype
        return z

    return inject
