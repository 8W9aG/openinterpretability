"""Scan one unit into :class:`~openinterpretability.core.schemas.ScanEvidence`.

The steps are reading the corpus, picking the unit, the scan, and the lens and
attribution that follow it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import click
from labinacan import sensitive  # cheap: Presidio loads only on the first search

from openinterpretability import audit_options
from openinterpretability.evidence_helpers import (
    _dispatch_scan,
    _random_unit_draw,
    _sample_corpus,
    _scan_batch_tokens,  # noqa: F401
    _scan_environment,  # noqa: F401
    _scan_evidence_record,
    _Texts,
)


def read_corpus(path: Path | None):
    """Return (snippets, description, sha256 of the corpus file, its CorpusSource or None).

    Args:
        path: Corpus file path (``.jsonl`` or plain text), or ``None`` for the built-in corpus.
    """
    from openinterpretability.corpus import jsonl_lines, load_source

    if path is None:
        from openinterpretability.core.schemas import BUILTIN_CORPUS
        from openinterpretability.data import sample_corpus

        texts = sample_corpus()
        return texts, BUILTIN_CORPUS, sha256("\n".join(texts).encode()), None
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    if path.suffix == ".jsonl":
        lines = [json.loads(line)["text"] for line in jsonl_lines(text)]
    else:  # a plain-text corpus keeps its old split, so its records reproduce
        lines = [line for line in text.splitlines() if line.strip()]
    digest = sha256(raw)
    source = load_source(path, digest)
    return lines, str(source) if source else path.name, digest, source


def read_labels(path: Path | None) -> dict[str, list[str | None]]:
    """Return the corpus's document labels (:data:`~openinterpretability.corpus.DOCUMENT_LABELS`).

    They are by label set, one per document in :func:`read_corpus` order. Only the sets
    that some document has are included.

    Args:
        path: Corpus JSONL file path, or ``None`` when using the built-in corpus.
    """
    from openinterpretability.corpus import DOCUMENT_LABELS, jsonl_lines

    if path is None or path.suffix != ".jsonl":
        return {}
    rows = [json.loads(line) for line in jsonl_lines(path.read_bytes().decode())]
    return {
        name: [row.get(field) for row in rows]
        for field, name in DOCUMENT_LABELS.items()
        if any(row.get(field) is not None for row in rows)
    }


def sha256(data: bytes) -> str:
    """The hex SHA-256 of ``data``.

    Args:
        data: Raw bytes to hash.
    """
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class ScanRequest:
    """What ``open-interpretability audit`` scans: the unit (or how to draw it) and the corpus.

    ``None`` for ``layer`` or the unit's index means "draw it" (with ``random_pick``).
    """

    model_name: str
    unit: str = "neuron"
    layer: int | None = None
    neuron: int | None = None
    pole: str | None = None
    head: int | None = None
    feature: int | None = None
    dictionary: str | None = None
    superposition: object | None = None  # its SuperpositionProfile, with unit="superposition"
    random_pick: bool = False
    seed: int | None = None
    corpus: Path | None = None
    top_k: int = audit_options.DEFAULT_TOP_K
    dtype: str | None = None
    window_tokens: int | None = None
    stride: int | None = None
    max_tokens: int | None = None
    sample_seed: int = 0
    selection: str | None = (
        None  # a chosen unit's selection (openinterpretability/audit_options.py)
    )
    inverse: bool = False  # an inverse claim on a default-on pole (inverse_claims.py)
    token_change: bool = False  # TokenChange evidence for the proposer (harness/token_change.py)


def scan_evidence(runner, request: ScanRequest, scan_cache=None):
    """Pick the unit, scan the corpus, then read the lens and the attribution.

    The scan reads the corpus, or a ``max_tokens`` sample of it. The vocabulary lens is
    for neurons and dictionary features. The attribution assigns the top examples' peaks
    to their context tokens, for neurons only. A neuron scan replays ``scan_cache`` when
    it holds the layer.

    Args:
        runner: Loaded model runner that executes the scan.
        request: Scan configuration naming the unit, corpus, and sampling options.
        scan_cache: Optional layer-scan cache replayed for neuron scans.
    """
    from openinterpretability.harness.dictionaries import dictionary_spec
    from openinterpretability.inverse_claims import check_scan

    unit = request.unit
    spec = dictionary_spec(request.dictionary) if unit == "feature" else None
    ident, seed = pick_unit(runner, request, spec)
    corpus = load_texts(runner, request)
    scan = run_scan(runner, request, ident, spec, corpus, scan_cache)
    provenance = scan_provenance(runner, request, seed, corpus, len(scan.values))
    if not scan.examples or scan.examples[0].max_activation <= 0:
        raise dead_unit(runner, ident, provenance)
    check_ceiling(runner, ident, scan.examples[0].max_activation)
    check_scan(ident, scan.values, scan.examples[0].max_activation, provenance, request.inverse)
    from openinterpretability.evidence_lenses import read_lenses, read_manifold

    lens, attribution = read_lenses(runner, request, ident, spec, corpus, scan)
    return _scan_evidence_record(
        runner,
        request,
        ident,
        scan,
        provenance,
        lens,
        attribution,
        opposite_pole(scan),
        read_manifold(runner, ident, scan),
    )


def pick_unit(runner, request: ScanRequest, spec):
    """Return the unit's identifier and the ``--random`` seed.

    Draws whatever ``request`` leaves unset. The draws come in a fixed order (layer,
    index, pole), so a seed replays.

    Args:
        runner: Loaded model runner providing layer and width metadata.
        request: Scan configuration specifying fixed indices or random draw options.
        spec: Dictionary preset spec when scanning a dictionary feature, else ``None``.
    """
    unit, layer, pole, seed = request.unit, request.layer, request.pole, request.seed
    if unit == "superposition":  # chosen, never drawn: its file names the direction
        from openinterpretability.harness.superpositions import superposition_identifier

        return superposition_identifier(request.model_name, layer, request.superposition), None
    index = {"head": request.head, "feature": request.feature}.get(unit, request.neuron)
    if not request.random_pick and (layer is None or index is None):
        raise click.UsageError(f"--layer and --{unit} are required unless --random is given.")
    if request.random_pick:
        layer, index, pole, seed = _random_unit_draw(runner, request, spec, index)
    return identifier(request, layer, index, pole), seed


def pole_forced(request: ScanRequest) -> bool | None:
    """Whether ``--pole`` fixed a random draw's pole. None for a chosen unit or a head.

    Args:
        request: Scan configuration to check for a fixed ``--pole`` on a random neuron draw.
    """
    if not request.random_pick or request.unit != "neuron":
        return None
    return request.pole is not None


def identifier(request: ScanRequest, layer: int, index: int, pole: str | None):
    """The identifier of the unit that ``request`` scans, at ``layer`` and ``index``.

    Args:
        request: Scan configuration naming the model, unit kind, and dictionary.
        layer: Layer index of the unit.
        index: Unit index within the layer.
        pole: Neuron pole (``"positive"`` or ``"negative"``), or ``None`` for other units.
    """
    from openinterpretability.core.schemas import (
        FeatureIdentifier,
        HeadIdentifier,
        NeuronIdentifier,
    )

    model_name = request.model_name
    if request.unit == "head":
        return HeadIdentifier(model_name=model_name, layer=layer, head_idx=index)
    if request.unit == "feature":
        return FeatureIdentifier(
            model_name=model_name, layer=layer, dictionary=request.dictionary, feature_idx=index
        )
    return NeuronIdentifier(
        model_name=model_name, layer=layer, neuron_idx=index, pole=pole or "positive"
    )


def load_texts(runner, request: ScanRequest) -> _Texts:
    """Read the corpus, take the ``max_tokens`` sample, and settle the window stride.

    Args:
        runner: Loaded model runner providing the tokenizer and context limit.
        request: Scan configuration naming the corpus path, token budget, and window stride.
    """
    from openinterpretability.harness.scan import default_stride

    corpus = request.corpus
    texts, corpus_name, corpus_sha, corpus_source = read_corpus(corpus)
    texts, labels, sample = _sample_corpus(
        runner, request, texts, read_labels(corpus), corpus_source
    )
    stride = request.stride
    if request.window_tokens is not None:
        stride = stride or default_stride(request.window_tokens)
    else:
        check_context(runner, texts)
    return _Texts(texts, corpus_name, corpus_sha, corpus_source, sample, stride, labels)


def run_scan(runner, request: ScanRequest, ident, spec, corpus: _Texts, scan_cache):
    """Scan the unit over the corpus with the scanner for its kind, timed as the scan stage.

    Args:
        runner: Loaded model runner that executes the scan.
        request: Scan configuration naming unit kind, ``top_k``, and window options.
        ident: Unit identifier from :func:`pick_unit`.
        spec: Dictionary preset spec when scanning a dictionary feature, else ``None``.
        corpus: Loaded texts, labels, and stride configuration from :func:`load_texts`.
        scan_cache: Optional layer-scan cache replayed for neuron scans.
    """
    from openinterpretability.core import costs

    how = ""
    if request.window_tokens is not None:
        how = f" as {request.window_tokens}-token windows every {corpus.stride} tokens"
    click.echo(f"Scanning {len(corpus.texts)} snippets{how} for {ident}…", err=True)
    with costs.stage("scan"):
        scan = _dispatch_scan(runner, request, ident, spec, corpus, scan_cache, _scan_batch_tokens)
    if request.unit == "neuron" and scan_cache is not None and scan_cache.last is not None:
        verb = "Replayed" if scan_cache.replayed else "Cached"
        click.echo(f"{verb} layer {ident.layer}'s scan: {scan_cache.last}", err=True)
    return scan


def scan_provenance(runner, request: ScanRequest, seed, corpus: _Texts, tokens_scanned: int):
    """Where and how the scan ran, for the evidence's provenance.

    Args:
        runner: Loaded model runner providing revision and environment details.
        request: Scan configuration providing dtype, window, and selection metadata.
        seed: Random draw seed to record when ``request.random_pick`` is True.
        corpus: Loaded corpus metadata and document labels from :func:`load_texts`.
        tokens_scanned: Total number of tokens scanned across the corpus.
    """
    from openinterpretability import __version__, names, syntax, toxicity
    from openinterpretability.core.confounds import PII_DETECTOR, PROGRAMMING_LANGUAGE
    from openinterpretability.core.schemas import ExperimentProvenance
    from openinterpretability.harness.environment import run_environment

    return ExperimentProvenance(
        model_revision=run_environment(runner).model_revision,
        dtype=request.dtype,
        corpus=corpus.name,
        corpus_sha256=corpus.sha256,
        n_snippets=len(corpus.texts),
        tokens_scanned=tokens_scanned,
        snippet_tokens=request.window_tokens,
        snippet_stride=corpus.stride if request.window_tokens is not None else None,
        selection=audit_options.selection(request.random_pick, request.selection),
        seed=seed if request.random_pick else None,
        pole_forced=pole_forced(request),
        harness_version=__version__,
        environment=_scan_environment(runner),
        corpus_source=corpus.source,
        corpus_week=corpus.source.corpus_week if corpus.source is not None else None,
        corpus_sample=corpus.sample,
        label_detector=f"{sensitive.detector(PII_DETECTOR)}; {names.DETECTOR}; {toxicity.DETECTOR}"
        + (f"; {syntax.detector()}" if PROGRAMMING_LANGUAGE in corpus.labels else ""),
    )


def opposite_pole(scan):
    """A neuron's other pole, recorded if it ever fired.

    Args:
        scan: Neuron scan result holding the opposite pole's examples and activations.
    """
    from openinterpretability.core.schemas import OppositePole
    from openinterpretability.harness.hooks import activation_histogram

    other = scan.opposite
    if other is None or not other.examples or other.examples[0].max_activation <= 0:
        return None
    return OppositePole(
        pole=other.pole,
        top_examples=other.examples,
        activation_histogram=activation_histogram(other.values),
    )


class Unauditable(click.ClickException):
    """The scan stopped on a unit that can't be audited; ``draw`` records it.

    Args:
        message: Error message shown when the scan stops.
        draw: Optional :class:`UnauditableDraw` record for the stopped unit.
    """

    def __init__(self, message: str, draw):
        super().__init__(message)
        self.draw = draw


class ScanCorrupt(click.ClickException):
    """The scan read values that its unit can't produce, so nothing is recorded."""


def draw(ident, outcome, share, provenance):
    """An unauditable draw of ``ident``, stamped now.

    Args:
        ident: Identifier of the unit that could not be audited.
        outcome: Stop reason string (for example, ``"dead"`` or ``"default_on"``).
        share: Active token share of the unit, or ``None`` if unavailable.
        provenance: Scan provenance record attached to the draw.
    """
    from datetime import UTC, datetime

    from openinterpretability.core.draws import UnauditableDraw

    share = None if share is None else round(share, 6)
    return UnauditableDraw(
        identifier=ident,
        outcome=outcome,
        active_share=share,
        provenance=provenance,
        timestamp=datetime.now(UTC),
    )


def dead_unit(runner, ident, provenance) -> Unauditable:
    """The stop for a unit that never fires on the scan, with the weight check on a neuron.

    Args:
        runner: Loaded model runner for the weight-based dead-neuron proof.
        ident: Identifier of the unit that produced zero activations.
        provenance: Scan provenance record attached to the draw.
    """
    from openinterpretability.core.identifiers import NeuronIdentifier
    from openinterpretability.harness.dead import prove_dead

    stop = draw(ident, "dead", None, provenance)
    if not isinstance(ident, NeuronIdentifier):
        return Unauditable(f"{ident} never activates on this corpus; try a larger --corpus.", stop)
    proof = prove_dead(runner, ident)
    stop = stop.model_copy(update={"proven_dead": proof.proven, "dead_bound": proof.bound})
    if proof.proven:
        return Unauditable(f"{ident} is dead: no input can make it fire ({proof.reason}).", stop)
    return Unauditable(
        f"{ident} never activates on this corpus, but the weights don't prove it dead "
        f"({proof.reason}); try a larger --corpus.",
        stop,
    )


def check_ceiling(runner, ident, peak: float) -> None:
    """Stop if the scan read a strength that the unit's activation can't produce.

    A GELU neuron's negative pole is never above about 0.170. A scan that reads more
    has measured something else, as the corrupt scan in #4581 did. So the evidence
    must not be stored.

    Args:
        runner: Loaded model runner providing the layer's activation ceiling.
        ident: Unit identifier to check when it is a negative neuron pole.
        peak: Maximum activation observed during the scan.
    """
    from openinterpretability.core.identifiers import NeuronIdentifier
    from openinterpretability.harness.dead import negative_pole_ceiling

    if not isinstance(ident, NeuronIdentifier) or ident.pole != "negative":
        return
    ceiling = negative_pole_ceiling(runner, ident.layer)
    if ceiling is not None and peak > ceiling:
        raise ScanCorrupt(
            f"The scan read {peak:.4g} on {ident}, but this pole can't exceed "
            f"{ceiling:.4g}. The measurement is wrong. Run the scan again, on CPU if "
            "it ran on a GPU."
        )


def check_default_on(ident, values, scale: float, provenance=None) -> None:
    """Stop if the unit is default-on (protocol 0.8).

    A default-on unit is active on so much of the scan that a hard negative of a few
    words would still fire. So it can't be audited as a detector. Most of GPT-2's negative
    poles are default-on (GELU's dip; docs/analyses/position-zero.md). The share is read
    from the histogram, as the review's `not_default_on` gate reads it.

    Args:
        ident: Unit identifier included in the error and draw record.
        values: Recorded token activations from the scan.
        scale: Activation scale for computing the active-share threshold.
        provenance: Optional scan provenance record for creating an :class:`UnauditableDraw`.
    """
    from openinterpretability.core.schemas import ReviewPolicy
    from openinterpretability.harness.hooks import activation_histogram

    policy = ReviewPolicy()
    share = activation_histogram(values).share_at_least(policy.activation_threshold * scale)
    if share >= policy.max_active_share:
        raise Unauditable(
            f"{ident} is default-on: it is active on {share:.0%} of the scan's tokens, so no "
            "hard negative can stay inactive and it can't be audited as a detector "
            "(docs/PROTOCOL.md §1).",
            draw(ident, "default_on", share, provenance) if provenance else None,
        )


def check_context(runner, texts) -> None:
    """Whole documents must fit the model's context (GPT-2 reads 1,024 positions).

    Args:
        runner: Loaded model runner providing the model's context limit and tokenizer.
        texts: Document strings to check against the context length limit.
    """
    config = getattr(runner.model, "config", None)
    limit = getattr(config, "n_positions", None) or getattr(config, "max_position_embeddings", None)
    if not limit or runner.tokenizer is None or not texts:
        return
    longest = max(len(runner.tokenizer.encode(t)) for t in texts)
    if longest > limit:
        raise click.UsageError(
            f"a document has {longest:,} tokens but the model reads at most {limit:,}; "
            f"scan windows instead, e.g. --window-tokens {limit // 2}."
        )
