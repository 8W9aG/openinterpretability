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

from openinterpretability.scans import audit_options
from openinterpretability.scans.evidence_checks import (  # noqa: F401  (re-exported)
    ScanCorrupt,
    Unauditable,
    check_ceiling,
    check_context,
    check_default_on,
    dead_unit,
    draw,
)
from openinterpretability.scans.evidence_helpers import (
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

    Returns:
        The four values.

    Examples:
        >>> path = getfixture("tmp_path") / "corpus.txt"
        >>> _ = path.write_text("One text.")
        >>> texts, name, _, source = read_corpus(path)
        >>> texts, name, source
        (['One text.'], 'corpus.txt', None)
    """
    from openinterpretability.corpora.corpus import jsonl_lines, load_source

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
    """Return the corpus's document labels (:data:`.corpus.DOCUMENT_LABELS`).

    They are by label set, one per document in :func:`read_corpus` order. Only the sets
    that some document has are included.

    Args:
        path: Corpus JSONL file path, or ``None`` when using the built-in corpus.

    Returns:
        The labels by label set, empty without any.

    Examples:
        >>> read_labels(None)
        {}
    """
    from openinterpretability.corpora.corpus import DOCUMENT_LABELS, jsonl_lines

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

    Returns:
        The 64 hex digits.

    Examples:
        >>> sha256(b"")[:8]
        'e3b0c442'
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
        None  # a chosen unit's selection (openinterpretability/scans/audit_options.py)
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

    Returns:
        The :class:`~openinterpretability.core.schemas.ScanEvidence`.

    Raises:
        dead_unit: The unit never fires on the corpus.
    """
    from openinterpretability.answers.inverse_claims import check_scan
    from openinterpretability.harness.dictionaries import dictionary_spec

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
    from openinterpretability.scans.evidence_lenses import read_lenses, read_manifold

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

    Returns:
        ``(identifier, seed)``. The seed is ``None`` for a chosen unit.

    Raises:
        click.UsageError: The unit is neither named nor drawn.

    Examples:
        >>> request = ScanRequest("m", layer=3, neuron=7, pole="negative")
        >>> unit, seed = pick_unit(None, request, None)
        >>> unit.slug, seed
        ('m/L3/N7-negative', None)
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

    Returns:
        Whether the pole was fixed, or ``None``.

    Examples:
        >>> pole_forced(ScanRequest("m", random_pick=True, pole="negative"))
        True
        >>> pole_forced(ScanRequest("m", layer=3, neuron=7)) is None
        True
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

    Returns:
        The neuron pole, head or dictionary feature.

    Examples:
        >>> identifier(ScanRequest("m"), 3, 7, "negative").slug
        'm/L3/N7-negative'
        >>> identifier(ScanRequest("m", unit="head"), 3, 2, None).slug
        'm/L3/H2'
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

    Returns:
        The texts, with what names them, their labels and the stride.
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

    Returns:
        What the scan found.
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

    Returns:
        The :class:`~openinterpretability.core.schemas.ExperimentProvenance`.
    """
    from openinterpretability import __version__
    from openinterpretability.core.analysis.confounds import PII_DETECTOR, PROGRAMMING_LANGUAGE
    from openinterpretability.core.schemas import ExperimentProvenance
    from openinterpretability.corpora import names, syntax, toxicity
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

    Returns:
        The pole's examples and histogram, or ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> opposite_pole(SimpleNamespace(opposite=None)) is None  # a head has no other pole
        True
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
