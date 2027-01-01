"""Scanning and patching one latent of a sparse dictionary (a transcoder or SAE).

A latent's strength is its activation (see :mod:`openinterpretability.harness.units`). The scan
reads the dictionary's input at its site, in one pass that stops at the feature's layer.
It counts the same tokens as a neuron scan (see :mod:`scan`). So the top examples,
histogram and confound profile mean the same for every kind of unit.

The same pass measures how well the whole dictionary reconstructs its output there. It
leaves out each piece's first token. So a record says whether its baseline was a
faithful one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from openinterpretability.core.schemas import DictionaryProfile, FeatureIdentifier
from openinterpretability.harness.dictionaries import (
    Dictionary,
    DictionarySpec,
    load_spec,
    spec_profile,
)
from openinterpretability.harness.hooks import Inputs, NeuronHookRunner
from openinterpretability.harness.patching.patcher import Effect, Positions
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
from openinterpretability.harness.sites import dictionary_io

ENCODE_CHUNK = 1024  # tokens encoded through the whole dictionary at once


@dataclass
class FeatureScanResult(ScanResult):
    """A latent's scan result, with its :class:`DictionaryProfile`."""

    profile: DictionaryProfile | None = None


class _Fit:
    """Running reconstruction error, output variance and L0 of a dictionary."""

    def __init__(self) -> None:
        self.tokens = 0
        self.error = self.sum_sq = self.l0 = 0.0
        self.total: torch.Tensor | None = None
        self.fired: torch.Tensor | None = None  # [n] latents active on some token

    def update(self, dictionary: Dictionary, x: torch.Tensor, out: torch.Tensor) -> None:
        """Accumulate reconstruction error, output variance, and sparsity on one batch.

        Args:
            dictionary: Dictionary being evaluated.
            x: Flattened input activations ``[tokens, d_in]`` at the dictionary input site.
            out: Flattened target outputs ``[tokens, d_out]`` at the dictionary output site.
        """
        for start in range(0, x.shape[0], ENCODE_CHUNK):
            xs, target = x[start : start + ENCODE_CHUNK], out[start : start + ENCODE_CHUNK]
            target = target.float().to(dictionary.w_dec.device)
            acts = dictionary.encode(xs)
            self.error += float(((dictionary.reconstruct(xs, acts) - target) ** 2).sum())
            self.l0 += float((acts > 0).sum())
            fired = (acts > 0).any(0)
            self.fired = fired if self.fired is None else self.fired | fired
            exact = target.cpu().double()  # MPS has no float64
            self.sum_sq += float((exact**2).sum())
            chunk = exact.sum(0)
            self.total = chunk if self.total is None else self.total + chunk
        self.tokens += x.shape[0]

    def stats(self) -> dict[str, float]:
        """Return explained variance, mean L0, and dead latent share from accumulated batches."""
        variance = self.sum_sq - float((self.total**2).sum()) / self.tokens
        explained = 1 - self.error / variance if variance > 0 else None
        return {
            "explained_variance": None if explained is None else round(explained, 6),
            "mean_l0": round(self.l0 / self.tokens, 4),
            "dead_share": round(1 - float(self.fired.float().mean()), 6),
        }


def scan_feature(
    runner: NeuronHookRunner,
    texts: Sequence[str],
    ident: FeatureIdentifier,
    spec: DictionarySpec,
    **options,
) -> FeatureScanResult:
    """Scan one latent: its top examples, strengths, confounds, and :class:`DictionaryProfile`.

    Args:
        runner: Hook runner holding the target model and tokenizer.
        texts: Corpus documents to scan.
        ident: Latent identifier specifying the layer and feature index.
        spec: Dictionary family specification for loading layer weights.
        **options: Keyword options forwarded to :func:`scan_latent`.

    Returns:
        :class:`FeatureScanResult` with examples, strengths, confounds, and fit profile.
    """
    dictionary = load_spec(spec, ident.layer, runner.device)

    def profile(**measured) -> DictionaryProfile:
        """Build a :class:`DictionaryProfile` with scan fit statistics.

        Args:
            **measured: Fit statistics measured during the scan.
        """
        return spec_profile(spec, ident.layer, n_features=dictionary.n_features, **measured)

    return scan_latent(runner, texts, ident, dictionary, spec.input_site, profile, **options)


def scan_latent(
    runner: NeuronHookRunner,
    texts: Sequence[str],
    ident,
    dictionary: Dictionary,
    input_site: str,
    profile,
    *,
    k: int = 20,
    batch_tokens: int = BATCH_TOKENS,
    min_count: int = 3,
    window_tokens: int | None = None,
    stride: int | None = None,
    taggers: Sequence[Tagger] = (),
) -> FeatureScanResult:
    """Scan latent ``ident.feature_idx`` of ``dictionary``, read at ``input_site``.

    ``profile(density=, tokens=, **fit)`` gives the result's profile from what the scan
    measured. Each of ``taggers`` labels the counted tokens, and its confound joins the
    profile's. A superposition scans this way too
    (:mod:`openinterpretability.harness.superpositions`).

    Args:
        runner: Hook runner holding the target model and tokenizer.
        texts: Corpus documents to scan.
        ident: Feature or superposition identifier carrying ``layer`` and ``feature_idx``.
        dictionary: Loaded dictionary for ``ident.layer``.
        input_site: Hook site name where ``dictionary`` reads its input.
        profile: Callable building the scan's :class:`DictionaryProfile` from fit stats.
        k: Maximum number of top activating examples to keep.
        batch_tokens: Token budget per forward batch.
        min_count: Minimum occurrences for a token or position confound entry.
        window_tokens: Maximum tokens per cut window, or ``None`` for full documents.
        stride: Stride between overlapping windows, or ``None`` for non-overlapping cuts.
        taggers: Optional token-level label taggers added to the confound profile.

    Returns:
        :class:`FeatureScanResult` containing top examples, values, confounds, and profile.

    Raises:
        ValueError: When ``runner`` has no tokenizer, ``feature_idx`` exceeds the dictionary
            width, or the corpus has no tokens to scan.
    """
    if runner.tokenizer is None:
        raise ValueError("a latent scan requires a tokenizer")
    layer, f = ident.layer, ident.feature_idx
    if f >= dictionary.n_features:
        raise ValueError(f"{ident}: the dictionary has {dictionary.n_features} latents")
    pieces = list(cut_pieces(runner.tokenizer, texts, window_tokens, stride))
    labels = LabelPass(runner.tokenizer, texts, taggers)
    confounds, top, fit, values, first = _feature_pass(
        runner, dictionary, input_site, layer, f, pieces, batch_tokens, labels
    )
    if not values:
        raise ValueError("the corpus has no tokens to scan")

    def read(inputs):
        """Return latent ``f``'s activations for encoded ``inputs``.

        Args:
            inputs: Tokenized batch dictionary passed to the model.
        """
        x, _ = dictionary_io(runner, inputs, layer, input_site)
        return dictionary.feature(x, f)

    density = round(sum(v > 0 for v in values) / len(values), 6)
    tokens = len(values)  # before settle, which can leave out first tokens
    examples, values, floor = settle(runner, read, values, first, top, k, labels.tokens)
    weak = weak_band_sample(top, runner.tokenizer, examples, floor)
    return FeatureScanResult(
        examples=examples,
        values=values,
        correlated=[],
        confounds=labels.finalize(confounds.finalize(runner.tokenizer, min_count), values),
        windows=len(pieces),
        first_token_floor=floor,
        weak_examples=weak,
        profile=profile(density=density, tokens=tokens, **fit.stats()),
    )


def _feature_pass(
    runner, dictionary, input_site: str, layer: int, f: int, pieces, batch_tokens, labels
):
    """Make one pass over ``pieces`` and return the accumulated scan state.

    That is the confounds (and ``labels``' counts), the top examples, and the dictionary's
    fit. It is also each counted token's strength, and whether it is a piece's first token.

    Args:
        runner: Hook runner holding the target model.
        dictionary: Loaded dictionary for ``layer``.
        input_site: Hook site name where ``dictionary`` reads its input.
        layer: Zero-based transformer layer index.
        f: Zero-based latent index inside ``dictionary``.
        pieces: Tokenized corpus windows to stream through the model.
        batch_tokens: Token budget per forward batch.
        labels: Running token-tagger accumulator updated on each batch.
    """
    confounds = ConfoundAccumulator()
    top = TopExamples()
    fit = _Fit()
    values: list[float] = []
    first: list[bool] = []
    for batch in batches(runner, pieces, batch_tokens):
        x, out = dictionary_io(runner, batch.encoded, layer, input_site)
        strengths = dictionary.feature(x, f).cpu()
        counted = batch.counted
        confounds.update(batch.ids[counted], batch.positions[counted], strengths[counted])
        labels.update(batch, strengths)
        values.extend(strengths[counted].tolist())
        first.extend(batch.first[counted].tolist())
        top.update(batch, strengths)
        # Not a piece's first token. Dictionaries aren't trained on that attention sink.
        # Its error can be 10^8 times the output's variance, and would swamp the fit.
        fitted = (counted & ~batch.first).to(x.device)
        fit.update(dictionary, x[fitted], out[fitted])
    return confounds, top, fit, values, first


@torch.no_grad()
def latent_activations(
    runner: NeuronHookRunner, dictionary: Dictionary, inputs: Inputs, layer: int, site: str
) -> torch.Tensor:
    """Return every latent's activation on one prompt as ``[seq, n]``.

    Args:
        runner: Hook runner holding the target model.
        dictionary: Loaded dictionary for ``layer``.
        inputs: Single prompt text or encoded input mapping.
        layer: Zero-based transformer layer index.
        site: Hook site name where ``dictionary`` reads its input.

    Returns:
        Float tensor of shape ``[seq, n_features]`` with every latent's activation.
    """
    x, _ = dictionary_io(runner, inputs, layer, site)
    return dictionary.encode(x[0])


@torch.no_grad()
def write_changes(
    runner: NeuronHookRunner,
    dictionary: Dictionary,
    ident: FeatureIdentifier,
    site: str,
    base: str,
    cf: str,
) -> tuple[Positions, int, torch.Tensor]:
    """Return where to patch and score, and every latent's write change up to there.

    The write change is ``|Δa| · |steps[f]|``, in units of the audited latent's activation.
    So the audited latent's own entry is ``|Δa|``.

    ``steps`` is the decoder of most dictionaries, and latents' decoder norms differ. So
    comparing writes, as heads do, matches the null latents to the audited one by how much
    each moves the output that they write to.

    Args:
        runner: Hook runner holding the target model.
        dictionary: Loaded dictionary for ``ident.layer``.
        ident: Audited latent identifier supplying the layer and reference feature index.
        site: Hook site name where ``dictionary`` reads its input.
        base: Clean prompt text.
        cf: Counterfactual prompt text.

    Returns:
        Tuple ``(positions, peak_position, write_changes)`` with the patching span, peak
        index, and scaled write change per latent.
    """
    a_b, a_c = (latent_activations(runner, dictionary, t, ident.layer, site) for t in (base, cf))
    norms = dictionary.steps.norm(dim=-1)
    scale = norms / norms[ident.feature_idx].clamp(min=1e-12)
    if a_b.shape != a_c.shape:
        return "last", -1, (a_b[-1] - a_c[-1]).abs() * scale
    position = int((a_b[:, ident.feature_idx] - a_c[:, ident.feature_idx]).abs().argmax())
    return "all", position, (a_b[: position + 1] - a_c[: position + 1]).abs().amax(0) * scale


def _feature_patch_hook(
    dictionary: Dictionary, a_src: torch.Tensor, span: slice, idx: torch.Tensor, n: int
):
    """Build a dictionary intervention callback that patches latents ``idx`` across ``span``.

    Args:
        dictionary: Dictionary supplying encoder features and decoder rows.
        a_src: Source prompt latent activations ``[seq, n_features]``.
        span: Sequence slice to patch (all positions or the last position).
        idx: Tensor of ``n`` latent indices patched into rows ``0..n-1``.
        n: Number of batched target rows in this chunk.
    """

    def inject(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Add each latent's patched decoder write to its own batch row of ``out``.

        Args:
            x: Dictionary input activations for the batched target prompt.
            out: Original dictionary output activations to modify on a clone.
        """
        a_tgt = dictionary.feature(x[0, span], idx)  # [span, n]; every row is the target
        delta = (a_src[span][:, idx] - a_tgt).T  # [n, span]
        out = out.clone()
        moved = delta.unsqueeze(-1) * dictionary.steps[idx].unsqueeze(1)  # [n, span, d]
        out[:n, span] += dictionary.write(x[:n, span], moved).to(out.dtype)
        return out

    return inject


@torch.no_grad()
def patch_features(
    runner: NeuronHookRunner,
    dictionary: Dictionary,
    site: str,
    source: Inputs,
    target: Inputs,
    layer: int,
    features: Sequence[int],
    *,
    effect: Effect,
    positions: Positions = "all",
    freeze_downstream: bool = False,
    direct_effect: bool = False,
    batch_size: int = 8,
) -> list[float]:
    """Return ``effect`` of patching each latent from ``source`` into ``target``.

    The dictionary's output (the MLP's, or the residual stream) gains
    ``(a_source − a_target) · W_dec[f]``, or what :meth:`Dictionary.write` makes of it.

    The dictionary counterpart of :meth:`ActivationPatcher.patch_many`. Each latent gets
    its own row of a batch. Later MLP outputs can be frozen against self-repair.

    Args:
        runner: Hook runner holding the target model.
        dictionary: Loaded dictionary for ``layer``.
        site: Hook site name where ``dictionary`` reads and writes.
        source: Donor prompt providing source latent activations.
        target: Recipient prompt receiving each single-latent patch.
        layer: Zero-based transformer layer index.
        features: Sequence of latent indices to patch one per batch row.
        effect: Metric callable taking ``(patched_logits, target_logits)``.
        positions: Positions to patch, ``"all"`` or ``"last"``.
        freeze_downstream: Whether to freeze later MLP outputs to prevent self-repair.
        direct_effect: Whether to also freeze later attention outputs and the final norm's
            scale, so that only the direct effect is measured.
        batch_size: Maximum number of latent patches evaluated in one forward batch.

    Returns:
        List of effect values in the order of ``features``.

    Raises:
        ValueError: When ``target`` has more than one prompt, or ``positions == "all"`` with
            mismatched source and target lengths.
    """
    from openinterpretability.harness.patching.downstream import target_pass
    from openinterpretability.harness.runtime.memory import stream_rows

    a_src = latent_activations(runner, dictionary, source, layer, site)  # [seq, n]
    target_enc = runner.encode(target)
    target_logits, _, held = target_pass(
        runner, target_enc, layer,
        freeze_downstream=freeze_downstream, direct_effect=direct_effect,
    )  # fmt: skip
    if target_logits.shape[0] != 1:
        raise ValueError("patch_features takes one source and one target prompt")
    if positions == "all" and a_src.shape[0] != target_logits.shape[1]:
        raise ValueError("source and target differ in length; use positions='last'")
    span = slice(None) if positions == "all" else slice(-1, None)
    batch_size = stream_rows(runner, target_logits.shape[1], batch_size, logits=True)

    effects: list[float] = []
    for start in range(0, len(features), batch_size):
        chunk = torch.tensor(list(features[start : start + batch_size]))
        n = len(chunk)
        batch = {k: v.repeat(n, *[1] * (v.dim() - 1)) for k, v in target_enc.items()}
        idx = chunk.to(dictionary.w_dec.device)
        inject = _feature_patch_hook(dictionary, a_src, span, idx, n)
        patched = held.run(runner, batch, dictionary_interventions={layer: (site, inject)})
        effects += [effect(patched[row : row + 1], target_logits) for row in range(n)]
    return effects
