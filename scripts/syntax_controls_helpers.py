"""Scoring, tagger, and corpus helpers for ``syntax_controls.py``.

This module holds the held-out R² accumulator, layer sweep, corpus sampler,
row formatters, and bracket-depth taggers used by ``syntax_controls.py``.
"""

from __future__ import annotations

from pathlib import Path

import torch

from openinterpretability.core.analysis.confounds import (
    BRACKET_DEPTH,
    INDENT_DEPTH,
    PROGRAMMING_LANGUAGE,
    SYNTAX_CONSTRUCT,
    SYNTAX_NODE,
)
from openinterpretability.corpora.corpus import DEFAULT_SAMPLE_SEED, sample_indices
from openinterpretability.corpora.syntax import (
    BRACKET,
    COMMENT,
    GRAMMARS,
    STRING,
    TOP_LEVEL,
    SyntaxTagger,
    _depth_label,
    _missing_closers,
    _paint,
    _runs,
    parse_labels,
)
from openinterpretability.harness.annotations import UNLABELLED, TokenLabels
from openinterpretability.harness.hooks import pole_strength
from openinterpretability.harness.scan import scan_chunks, scan_neuron
from openinterpretability.scans.evidence import read_corpus, read_labels

MAX_LEVELS = 16  # more than any syntax label set has
TOP_POLES = 5
POLES = ("positive", "negative")
CODE, INSIDE = "code", "inside"  # the variants of a depth label set


def depth_variants(tokens: TokenLabels, labels: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return ``labels`` with each depth set's two narrower variants.

    The ``code`` variant leaves out comments and strings, so a licence header can't explain
    it. The ``inside`` variant also leaves out depth 0. So only a pole that tells one
    depth from another scores on it, and a pole that tells inside from outside doesn't.

    Args:
        tokens: Container holding tagger names and label vocabularies.
        labels: Mapping from label-set name to per-token label IDs.
    """
    names = tokens.names[SYNTAX_NODE]
    prose = torch.tensor(
        [names[int(i)] in (COMMENT, STRING) if i >= 0 else True for i in labels[SYNTAX_NODE]]
    )
    out = dict(labels)
    for name in (BRACKET_DEPTH, INDENT_DEPTH):
        zero = tokens.names[name].index("0") if "0" in tokens.names[name] else -2
        code = labels[name].where(~prose, UNLABELLED)
        out[f"{name}, {CODE}"] = code
        out[f"{name}, {CODE}, {INSIDE}"] = code.where(code != zero, UNLABELLED)
    return out


def closers_added(text: str, language: str) -> tuple[list[str], list[str]]:
    """Label ``text`` with the first fix for cut documents: add the open brackets' closers.

    This was the tagger before it searched endings
    (``openinterpretability.corpora.syntax.parse_labels``), kept so the stability table can compare
    the two.

    Args:
        text: Source code text to tag.
        language: Grammar name in ``GRAMMARS`` for parsing ``text``.
    """
    nodes, constructs = _paint(text, language)
    closers = _missing_closers(text, nodes)
    if not closers:
        return nodes, constructs
    nodes, constructs = _paint(text + closers, language)
    return nodes[: len(text)], constructs[: len(text)]


def stability(rows: list[dict], parse, cut: int) -> list[dict]:
    """Compare ``parse``'s labels of a document's first ``cut`` characters with the whole file's.

    ``rows`` holds whole files. The labels of a whole file come from ``parse_labels`` for
    every method, so each method has the same reference. Only files longer than ``cut``
    count. A label that the cut does not change agrees. ``lost_construct`` is the share of
    characters inside a construct in the whole file that read as top level after the cut.

    Args:
        rows: Corpus rows holding full source texts and their languages.
        parse: Tagger callable taking ``(text, language)`` and returning node and construct labels.
        cut: Prefix character length at which to test label stability.
    """
    totals: dict[str, list[int]] = {}
    for row in rows:
        text, language = row["text"], row["code_language"]
        if language not in GRAMMARS or len(text) <= cut:
            continue
        nodes, constructs = parse_labels(text, language)
        short_nodes, short_constructs = parse(text[:cut], language)
        inside = [c != TOP_LEVEL for c in constructs[:cut]]
        lost = sum(i and c == TOP_LEVEL for i, c in zip(inside, short_constructs, strict=True))
        # strict=False lets a cut parse of a slightly shorter prefix still count agreements.
        counts = (
            1,
            cut,
            sum(a == b for a, b in zip(nodes, short_nodes, strict=False)),
            sum(a == b for a, b in zip(constructs, short_constructs, strict=False)),
            sum(inside),
            lost,
        )
        for key in (language, "all"):
            totals[key] = [a + b for a, b in zip(totals.get(key, [0] * 6), counts, strict=True)]
    return [
        {
            "language": key,
            "documents": t[0],
            "node_agreement": round(t[2] / t[1], 4),
            "construct_agreement": round(t[3] / t[1], 4),
            "lost_construct": round(t[5] / max(t[4], 1), 4),
        }
        for key, t in sorted(totals.items())
    ]


class HeldOutR2:
    """The sums that give per-label means in two folds, for one label set.

    Args:
        width: Number of neuron poles tracked across both folds.
    """

    def __init__(self, width: int) -> None:
        self.sums = torch.zeros(2, MAX_LEVELS, width, dtype=torch.float64)
        self.counts = torch.zeros(2, MAX_LEVELS, dtype=torch.float64)
        self.squares = torch.zeros(2, width, dtype=torch.float64)

    def update(self, fold: int, labels: torch.Tensor, values: torch.Tensor) -> None:
        """Add one window's labelled tokens: ``labels`` is ``[n]``, ``values`` is ``[n, width]``.

        Args:
            fold: Fold index, ``0`` or ``1``.
            labels: Label IDs of shape ``[n]``.
            values: Pole activations of shape ``[n, width]``.
        """
        seen = labels != UNLABELLED
        labels, values = labels[seen], values[seen].double()
        self.sums[fold].index_add_(0, labels, values)
        self.counts[fold] += torch.bincount(labels, minlength=MAX_LEVELS).double()
        self.squares[fold] += (values * values).sum(0)

    def r2(self) -> torch.Tensor:
        """Each pole's held-out R², averaged over the two ways to split the folds."""
        scores = [self._score(train, 1 - train) for train in (0, 1)]
        return (scores[0] + scores[1]) / 2

    def _score(self, train: int, test: int) -> torch.Tensor:
        """Return each pole's held-out R² trained on ``train`` and scored on ``test``.

        Args:
            train: Fold index supplying per-label means.
            test: Fold index on which to score predictions.
        """
        means = self.sums[train] / self.counts[train].clamp(min=1).unsqueeze(1)
        sums, counts = self.sums[test], self.counts[test].unsqueeze(1)
        errors = self.squares[test] - 2 * (means * sums).sum(0) + (means**2 * counts).sum(0)
        total = counts.sum()
        spread = self.squares[test] - sums.sum(0) ** 2 / total.clamp(min=1)
        return torch.where(spread > 1e-9, 1 - errors / spread.clamp(min=1e-9), 0.0)


def _pad(labels: torch.Tensor, size: int) -> torch.Tensor:
    """Pad or truncate ``labels`` to length ``size`` with ``UNLABELLED``.

    Args:
        labels: Source label tensor to resize.
        size: Target length of the output tensor.
    """
    out = torch.full((size,), UNLABELLED, dtype=torch.long)
    out[: min(size, labels.numel())] = labels[:size]
    return out


def sweep_layer(runner, tokens: TokenLabels, pieces, layer: int, variants: bool = True) -> dict:
    """Return each label set's held-out R² per pole, with and without the link to the text.

    Args:
        runner: Model runner supplying activations and MLP width.
        tokens: Container producing labels for each piece.
        pieces: Tokenized text pieces to scan.
        layer: Layer index to sweep.
        variants: If true, add the narrower ``code`` and ``inside`` depth variants.
    """
    width = 2 * runner.mlp_width(layer)
    names = [t.name for t in tokens.taggers]
    for depth in (BRACKET_DEPTH, INDENT_DEPTH) if variants else ():
        names += [f"{depth}, {CODE}", f"{depth}, {CODE}, {INSIDE}"]
    real = {n: HeldOutR2(width) for n in names}
    null = {n: HeldOutR2(width) for n in names}
    other: dict | None = None  # the labels of a window from the document before this one
    current: dict | None = None
    current_doc = None
    for chunk in scan_chunks(runner, pieces, layer):
        acts = chunk.acts.float()
        values = torch.cat([pole_strength(acts, pole) for pole in POLES], dim=1).cpu()
        for piece, row in chunk.rows():
            labels = tokens.of(piece, chunk.ids[row])
            if variants:
                labels = depth_variants(tokens, labels)
            counted = chunk.counted[row]
            if piece.doc != current_doc:
                other, current, current_doc = current, labels, piece.doc
            for name in names:
                real[name].update(piece.doc % 2, labels[name][counted], values[row][counted])
                if other is not None:
                    shifted = _pad(other[name], counted.numel())[counted]
                    null[name].update(piece.doc % 2, shifted, values[row][counted])
    return {n: (real[n].r2(), null[n].r2()) for n in names}


def load_code(runner, corpus: Path, max_tokens: int):
    """Return a sample of the corpus's documents that have a grammar, and their languages.

    Args:
        runner: Model runner supplying the tokenizer.
        corpus: Path to the JSONL corpus file.
        max_tokens: Maximum number of tokens to sample.
    """
    texts = read_corpus(corpus)[0]
    languages = read_labels(corpus)[PROGRAMMING_LANGUAGE]
    kept = [i for i, language in enumerate(languages) if language in GRAMMARS]
    picked, sample = sample_indices(
        runner.tokenizer, [texts[i] for i in kept], max_tokens, DEFAULT_SAMPLE_SEED
    )
    return [texts[kept[i]] for i in picked], [languages[kept[i]] for i in picked], sample


def layer_row(layer: int, width: int, name: str, real: torch.Tensor, null: torch.Tensor) -> dict:
    """One layer's result for one label set.

    Args:
        layer: Layer index for this summary row.
        width: Number of neurons in the layer's MLP.
        name: Label-set name.
        real: Held-out R² tensor for each pole on aligned labels.
        null: Held-out R² tensor for each pole on shifted-document labels.
    """
    top = real.topk(TOP_POLES)
    return {
        "kind": "layer",
        "layer": layer,
        "label_set": name,
        "top": [
            {"neuron": int(i) % width, "pole": POLES[int(i) // width], "r2": round(float(r), 4)}
            for r, i in zip(top.values, top.indices, strict=True)
        ],
        "null_max_r2": round(float(null.max()), 4),
        "median_r2": round(float(real.median()), 5),
        "poles_above_null": int((real > null.max()).sum()),
    }


def winner_row(runner, texts, name, best: dict, window, taggers) -> dict:
    """Scan a label set's best pole as an audit would, and return what the scan records.

    Args:
        runner: Model runner to scan the winning pole on.
        texts: Sampled code documents for scanning.
        name: Label-set name that produced the winner.
        best: Dictionary identifying the winning layer, neuron, pole, and score.
        window: Scan window size in tokens, or ``None`` for the model default.
        taggers: Syntax taggers for ``scan_neuron``.
    """
    scan = scan_neuron(
        runner, texts, best["layer"], best["neuron"], best["pole"], k=10,
        window_tokens=window, taggers=taggers,
    )  # fmt: skip
    confounds = scan.confounds
    return {
        "kind": "winner",
        "label_set": name,
        **best,
        "token_r2": confounds.token_r2,
        "position_r2": confounds.position_r2,
        "labels": {k: v.r2 for k, v in confounds.labels.items()},
        "levels": {
            k: [s.model_dump() for s in v.levels]
            for k, v in confounds.labels.items()
            if k in (BRACKET_DEPTH, INDENT_DEPTH, SYNTAX_CONSTRUCT, SYNTAX_NODE)
        },
        "examples": [
            {"peak": e.tokens[e.max_token_index], "at": e.peak_labels} for e in scan.examples[:6]
        ],
    }


def literal_depths(text: str, opener: str, closer: str) -> list[str]:
    """Return each character's depth of ``opener``, counted in the text with no parser.

    Args:
        text: Source text to scan character by character.
        opener: Opening bracket character that increments depth.
        closer: Closing bracket character that decrements depth.
    """
    out, depth = [], 0
    for char in text:
        depth += char == opener
        out.append(_depth_label(depth))
        depth = max(0, depth - (char == closer))
    return out


def parsed_depths(text: str, language: str, opener: str, closer: str) -> list[str]:
    """Return each character's depth of ``opener``, where the parser calls it a bracket.

    Args:
        text: Source text to parse and score.
        language: Grammar name in ``GRAMMARS`` for parsing ``text``.
        opener: Opening bracket character that increments depth.
        closer: Closing bracket character that decrements depth.
    """
    nodes, _ = parse_labels(text, language)
    out, depth = [], 0
    for char, node in zip(text, nodes, strict=True):
        depth += node == BRACKET and char == opener
        out.append(_depth_label(depth))
        depth = max(0, depth - (node == BRACKET and char == closer))
    return out


def bracket_kind_taggers(languages) -> list[SyntaxTagger]:
    """Return one tagger per way to count depth: by bracket kind, with and without a parser.

    Args:
        languages: Sequence of programming language names per document ID.
    """

    def parsed(opener: str, closer: str):
        """Return a tagger function counting parser-verified brackets of one kind.

        Args:
            opener: Opening bracket character that increments depth.
            closer: Closing bracket character that decrements depth.
        """
        return lambda doc, text: _runs(parsed_depths(text, languages[doc], opener, closer))

    def literal(opener: str, closer: str):
        """Return a tagger function counting raw bracket characters without parsing.

        Args:
            opener: Opening bracket character that increments depth.
            closer: Closing bracket character that decrements depth.
        """
        # Every tagger takes the document's index too.
        return lambda doc, text: _runs(literal_depths(text, opener, closer))  # noqa: ARG005

    return [
        SyntaxTagger("round depth", parsed("(", ")")),
        SyntaxTagger("square depth", parsed("[", "]")),
        SyntaxTagger("curly depth", parsed("{", "}")),
        SyntaxTagger("literal round depth", literal("(", ")")),
    ]
