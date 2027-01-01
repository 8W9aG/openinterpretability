"""Private corpus, scan dispatch, and environment helpers for :mod:`.evidence`."""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import click
from labinacan import sensitive  # cheap: Presidio loads only on the first search

if TYPE_CHECKING:
    from openinterpretability.evidence import ScanRequest


@dataclass
class _Texts:
    """The scanned snippets and where they came from."""

    texts: list[str]
    name: str
    sha256: str
    source: object
    sample: object
    stride: int | None
    labels: dict[str, list[str | None]] = field(default_factory=dict)  # by label set

    def taggers(self):
        """Return the document taggers, the syntax taggers, then the match taggers.

        There is one document tagger per label set that the corpus carries. The syntax
        taggers run only on a corpus that records programming languages.
        """
        from openinterpretability import names, syntax, toxicity
        from openinterpretability.core.analysis.confounds import (
            HATE_SPEECH,
            NAMES,
            PART_OF_SPEECH,
            PERSONAL_DATA,
            POSTAL_ADDRESSES,
            PROGRAMMING_LANGUAGE,
            TOXICITY,
        )
        from openinterpretability.harness.scanning.annotations import DocumentLabels, MatchTagger

        languages = self.labels.get(PROGRAMMING_LANGUAGE)
        return [
            *(DocumentLabels(name, labels) for name, labels in self.labels.items()),
            *(syntax.syntax_taggers(languages) if languages else ()),
            MatchTagger(PERSONAL_DATA, sensitive.pii_matches),
            MatchTagger(TOXICITY, toxicity.toxicity_matches),
            MatchTagger(HATE_SPEECH, toxicity.hate_matches),
            MatchTagger(NAMES, names.person_matches),
            MatchTagger(PART_OF_SPEECH, names.pos_matches),
            MatchTagger(POSTAL_ADDRESSES, sensitive.address_matches),
        ]


def _scan_environment(runner):
    """The runner's environment, with the scan's backend if the scan ran on the ANE.

    Args:
        runner: Loaded model runner whose environment and scan backend to record.
    """
    from openinterpretability.harness.runtime.environment import run_environment

    environment = run_environment(runner)
    backend = getattr(runner, "scan_backend", None)
    if backend is not None and backend.used:
        from openinterpretability.harness.ane import convert

        update = {"scan_backend": backend.name, "coremltools_version": convert.version()}
        environment = environment.model_copy(update=update)
    return environment


def _scan_batch_tokens(runner) -> int:
    """The scan's batch: the usual one, or a larger one when the model streams from disk.

    A streamed scan reads its layers once per batch, so fewer, larger batches read them
    fewer times (:func:`openinterpretability.harness.runtime.memory.stream_batch_tokens`).

    Args:
        runner: Loaded model runner checked for streamed layer execution.
    """
    from openinterpretability.harness.runtime import memory
    from openinterpretability.harness.scanning.scan import BATCH_TOKENS

    if not memory.is_streamed(runner.model):
        return BATCH_TOKENS
    dtype = next(runner.model.parameters()).dtype
    have = memory.available_bytes()
    tokens = memory.stream_batch_tokens(runner.model.config, dtype, have, BATCH_TOKENS)
    click.echo(f"Streaming: scanning {tokens:,} tokens per batch.", err=True)
    return tokens


def _random_unit_draw(runner, request: ScanRequest, spec, index: int | None):
    """Draw unset layer, index, and pole in fixed order for a ``--random`` request.

    Args:
        runner: Loaded model runner providing layer and width metadata.
        request: Scan configuration specifying unit kind, seed, and fixed fields.
        spec: Dictionary preset spec when scanning a dictionary feature, else ``None``.
        index: Pre-selected unit index, or ``None`` to draw one at random.
    """
    import random

    from openinterpretability.harness.dictionaries import load_spec

    unit, layer, pole, seed = request.unit, request.layer, request.pole, request.seed
    seed = secrets.randbits(32) if seed is None else seed
    rng = random.Random(seed)
    if layer is None:  # a dictionary's layers are the ones its features can come from
        layer = rng.choice(spec.layers) if spec else rng.randrange(runner.n_layers)
    if unit == "feature":
        width = load_spec(spec, layer, runner.device).n_features
    else:
        width = runner.n_heads if unit == "head" else runner.mlp_width(layer)
    index = rng.randrange(width) if index is None else index
    if unit == "neuron":
        pole = rng.choice(["positive", "negative"]) if pole is None else pole
    return layer, index, pole, seed


def _sample_corpus(runner, request: ScanRequest, texts, labels, corpus_source):
    """Warn on unsourced custom corpora and take the ``max_tokens`` sample when requested.

    Args:
        runner: Loaded model runner providing the tokenizer.
        request: Scan configuration supplying ``corpus``, ``max_tokens``, and ``sample_seed``.
        texts: Full list of corpus snippet strings.
        labels: Document label lists keyed by label set name.
        corpus_source: Loaded ``CorpusSource`` metadata, or ``None`` if absent.
    """
    corpus = request.corpus
    if corpus is not None and corpus_source is None:
        from openinterpretability.corpus import source_path

        click.echo(
            f"warning: {corpus} has no {source_path(corpus).name} describing these bytes, "
            "so nobody can rebuild this scan's corpus. "
            "Build corpora with `open-interpretability corpus`; "
            "for the registry's corpus, see the README.",
            err=True,
        )
    sample = None
    if request.max_tokens:
        from openinterpretability.corpus import sample_indices

        picked, sample = sample_indices(
            runner.tokenizer, texts, request.max_tokens, request.sample_seed
        )
        # Filter texts and labels together so indices stay aligned.
        texts = [texts[i] for i in picked]
        labels = {name: [values[i] for i in picked] for name, values in labels.items()}
        click.echo(f"Sampled {sample}", err=True)
    return texts, labels, sample


def _dispatch_scan(
    runner, request: ScanRequest, ident, spec, corpus: _Texts, scan_cache, batch_tokens_fn
):
    """Run the scanner matching ``request.unit`` over ``corpus``.

    Args:
        runner: Loaded model runner that executes the scan.
        request: Scan configuration naming unit kind, ``top_k``, and window options.
        ident: Unit identifier from ``pick_unit``.
        spec: Dictionary preset spec when scanning a dictionary feature, else ``None``.
        corpus: Loaded texts, labels, and stride configuration.
        scan_cache: Optional layer-scan cache replayed for neuron scans.
        batch_tokens_fn: Callable returning the batch token count for neuron scans.
    """
    from openinterpretability.harness.features import scan_feature
    from openinterpretability.harness.heads import scan_head
    from openinterpretability.harness.scanning.scan import scan_neuron
    from openinterpretability.harness.superpositions import scan_superposition

    texts, unit, top_k = corpus.texts, request.unit, request.top_k
    windows = {"window_tokens": request.window_tokens, "stride": corpus.stride}
    taggers = corpus.taggers()
    if unit == "head":
        return scan_head(runner, texts, ident, k=top_k, taggers=taggers, **windows)
    if unit == "feature":
        return scan_feature(runner, texts, ident, spec, k=top_k, taggers=taggers, **windows)
    if unit == "superposition":
        return scan_superposition(
            runner, texts, ident, request.superposition, k=top_k, taggers=taggers, **windows
        )
    # Neuron scans ask for batch_tokens only here so other unit kinds skip memory checks.
    return scan_neuron(
        runner,
        texts,
        ident.layer,
        ident.neuron_idx,
        ident.pole,
        k=top_k,
        cache=scan_cache,
        taggers=taggers,
        batch_tokens=batch_tokens_fn(runner),
        **windows,
    )


def _scan_evidence_record(
    runner, request: ScanRequest, ident, scan, provenance, lens, attribution, opposite, manifold
):
    """Build the :class:`ScanEvidence` record from scan, lens, and manifold results.

    Args:
        runner: Loaded model runner providing ``n_heads`` for head units.
        request: Scan configuration specifying unit kind and inverse claim mode.
        ident: Unit identifier.
        scan: Completed scan result containing examples, values, and profiles.
        provenance: Provenance record built for the scan.
        lens: Vocabulary lens output, or ``None``.
        attribution: Input attribution output, or ``None``.
        opposite: Opposite-pole summary, or ``None``.
        manifold: Manifold check output, or ``None``.
    """
    from openinterpretability.core.schemas import ScanEvidence
    from openinterpretability.harness.hooks import activation_histogram

    unit = request.unit
    # Populate only the profile field matching this unit kind.
    return ScanEvidence(
        identifier=ident,
        top_examples=scan.examples,
        weak_band_examples=scan.weak_examples,
        activation_histogram=activation_histogram(scan.values),
        first_token_floor=scan.first_token_floor,
        provenance=provenance,
        confounds=scan.confounds,
        correlated_neurons=scan.correlated,
        vocabulary_lens=lens,
        input_attribution=attribution,
        head_profile=scan.profile if unit == "head" else None,
        model_n_heads=runner.n_heads if unit == "head" else None,
        dictionary_profile=scan.profile if unit == "feature" else None,
        superposition_profile=scan.profile if unit == "superposition" else None,
        opposite_pole=opposite,
        manifold=manifold,
        claim="inverse" if request.inverse else "detector",
    )
