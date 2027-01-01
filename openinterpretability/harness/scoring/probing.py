"""Linear probes for a pole's concept, compared with the pole itself.

Labelled text is JSON lines ``{"text": ..., "spans": [[start, end], ...]}``: character
spans where the concept holds, marked by a rule that never sees the model. A token is
positive when its characters overlap a span. Texts are cut into windows as a scan cuts
them. Each window's first token is dropped: it is the attention sink, and some
early-layer poles have a floor there.

At each kept token the probe reads the layer's MLP hidden activation (signed, every
neuron) and the residual stream after the layer's block. It fits:

* a *logistic* probe on standardised features with an L2 penalty, classes weighted
  equally;
* a *mass-mean* probe, the difference of the class means in raw activation space
  (Marks & Tegmark, 2023);
* *k-sparse* logistic probes on the k neurons with the largest standardised class-mean
  difference (Gurnee et al., 2023).

Every score's threshold is fitted on the training tokens and tested on held-out ones.
Each score has a bootstrap interval over the held-out documents
(:mod:`openinterpretability.harness.scoring.probe_scores`).
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import torch

from openinterpretability.core.analysis.probing import (
    BOOTSTRAP_RESAMPLES,
    RANDOM_DIRECTIONS,
    NeuronScore,
)
from openinterpretability.core.identifiers import Pole
from openinterpretability.core.schemas import ACTIVATION_THRESHOLD
from openinterpretability.harness.hooks import NeuronHookRunner, _StopForward, pole_strength
from openinterpretability.harness.scoring.probe_scores import Draws, bootstrap_draws, with_intervals
from openinterpretability.harness.scoring.probing_scores import (  # noqa: F401 - re-exported
    DEFAULT_L2,
    NEEDED_MARGIN,
    SPARSE_KS,
    auroc,
    balanced_accuracy,
    cosine,
    fit_logistic,
    fit_probes,
    fit_threshold,
    held_out_score,
    mass_mean,
    neurons_needed,
    separation,
    site_probes,
    sparse_curve,
    standardiser,
)


@dataclass(frozen=True)
class Window:
    """One window of labelled text: its token ids, their labels and its document."""

    ids: list[int]
    labels: list[bool]
    document: int


@dataclass(frozen=True)
class TokenSet:
    """The kept tokens' hidden activations, residual stream, labels and documents."""

    hidden: torch.Tensor  # [n, d_mlp]
    residual: torch.Tensor  # [n, d_model]
    labels: torch.Tensor  # [n] bool
    documents: torch.Tensor  # [n] long: the document of each token

    @property
    def counts(self) -> tuple[int, int]:
        """(positive, negative) token counts.

        Examples:
            >>> ts = TokenSet(
            ...     torch.zeros(3, 2), torch.zeros(3, 2),
            ...     torch.tensor([True, False, True]), torch.tensor([0, 0, 1]),
            ... )
            >>> ts.counts
            (2, 1)
        """
        pos = int(self.labels.sum())
        return pos, len(self.labels) - pos


def read_labels(path: Path) -> list[tuple[str, list[tuple[int, int]]]]:
    """The labelled texts in a concept set file, with their spans.

    Args:
        path: JSONL file where each line has ``text`` and optional ``spans``.

    Returns:
        List of ``(text, spans)`` tuples parsed from non-empty JSON lines.

    Examples:
        >>> p = getfixture("tmp_path") / "labels.jsonl"
        >>> _ = p.write_text('{"text": "hi there", "spans": [[0, 2]]}', encoding="utf-8")
        >>> read_labels(p)
        [('hi there', [(0, 2)])]
    """
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows.append((row["text"], [(int(s), int(e)) for s, e in row.get("spans", [])]))
    return rows


def label_tokens(tokenizer, text: str, spans: Sequence[tuple[int, int]]):
    """Token ids of ``text`` and whether each token overlaps a span (needs a fast tokenizer).

    Args:
        tokenizer: Fast tokenizer supporting ``return_offsets_mapping=True``.
        text: Document text to tokenize.
        spans: Character ``(start, end)`` spans marking positive concept occurrences.

    Returns:
        Tuple ``(token_ids, labels)`` with one boolean label per token.

    Examples:
        >>> tok = lambda t, **kw: {"input_ids": [1, 2], "offset_mapping": [(0, 2), (3, 8)]}
        >>> label_tokens(tok, "hi there", [(0, 2)])
        ([1, 2], [True, False])
    """
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    labels = [any(s < end and start < e for s, e in spans) for start, end in enc["offset_mapping"]]
    return list(enc["input_ids"]), labels


def windows(tokenizer, rows, window_tokens: int) -> list[Window]:
    """Cut each labelled text into windows of at most ``window_tokens`` tokens.

    Args:
        tokenizer: Fast tokenizer used to tokenize and label each document.
        rows: Sequence of ``(text, spans)`` pairs from :func:`read_labels`.
        window_tokens: Maximum number of tokens per window.

    Returns:
        List of multi-token :class:`Window` slices preserving document indices.

    Examples:
        >>> tok = lambda t, **kw: {
        ...     "input_ids": [1, 2, 3], "offset_mapping": [(0, 1), (1, 2), (2, 3)]
        ... }
        >>> windows(tok, [("abc", [(1, 2)])], window_tokens=2)
        [Window(ids=[1, 2], labels=[False, True], document=0)]
    """
    out = []
    for doc, (text, spans) in enumerate(rows):
        ids, labels = label_tokens(tokenizer, text, spans)
        for start in range(0, len(ids), window_tokens):
            if len(ids) - start > 1:  # a lone token is only a first token
                cut = slice(start, start + window_tokens)
                out.append(Window(ids[cut], labels[cut], doc))
    return out


def choose_tokens(
    wins: Sequence[Window], max_positive: int, max_negative: int, seed: int
) -> list[list[int]]:
    """Return the positions to keep in each window.

    That is every position but the first, sampled down to at most ``max_positive``
    positive and ``max_negative`` negative tokens.

    Args:
        wins: Labelled token windows to sample from.
        max_positive: Maximum number of positive token positions to keep.
        max_negative: Maximum number of negative token positions to keep.
        seed: Random seed controlling deterministic subsampling.

    Returns:
        List with one list of kept non-initial token indices per window.

    Examples:
        >>> w = Window(ids=[1, 2, 3, 4], labels=[True, True, False, False], document=0)
        >>> choose_tokens([w], max_positive=1, max_negative=1, seed=0)
        [[1, 3]]
    """
    pos, neg = [], []
    for w, win in enumerate(wins):
        for i in range(1, len(win.ids)):
            (pos if win.labels[i] else neg).append((w, i))
    rng = random.Random(seed)
    keep = [[] for _ in wins]
    for group, cap in ((pos, max_positive), (neg, max_negative)):
        for w, i in sorted(rng.sample(group, min(cap, len(group)))):
            keep[w].append(i)
    return keep


@torch.no_grad()
def collect(
    runner: NeuronHookRunner,
    wins: Sequence[Window],
    keep: Sequence[Sequence[int]],
    layer: int,
    batch_size: int = 16,
) -> TokenSet:
    """The hidden activations and residual stream of ``layer`` at the kept positions.

    Args:
        runner: Hook runner holding the model and tokenizer.
        wins: Labelled token windows.
        keep: Token positions to keep within each window in ``wins``.
        layer: Decoder layer index to read activations from.
        batch_size: Number of windows evaluated per forward pass.

    Returns:
        :class:`TokenSet` containing concatenated hidden activations, residual activations,
        labels, and document indices for the kept positions.
    """
    hidden, residual, labels, documents = [], [], [], []
    todo = [(w, k) for w, k in zip(wins, keep, strict=True) if k]
    pad = runner.tokenizer.pad_token_id or 0
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        width = max(len(w.ids) for w, _ in batch)
        ids = torch.tensor([w.ids + [pad] * (width - len(w.ids)) for w, _ in batch])
        mask = torch.tensor([[1] * len(w.ids) + [0] * (width - len(w.ids)) for w, _ in batch])
        seen = _run_to(runner, layer, ids, mask)
        for row, (win, positions) in enumerate(batch):
            hidden.append(seen["hidden"][row, positions])
            residual.append(seen["residual"][row, positions])
            labels += [win.labels[i] for i in positions]
            # The bootstrap resamples whole documents, so each token keeps its document.
            documents += [win.document] * len(positions)
    return TokenSet(
        torch.cat(hidden),
        torch.cat(residual),
        torch.tensor(labels, dtype=torch.bool),
        torch.tensor(documents, dtype=torch.long),
    )


def _run_to(runner: NeuronHookRunner, layer: int, ids, mask) -> dict[str, torch.Tensor]:
    """Run until ``layer``'s block is done, recording its MLP hidden layer and output.

    Args:
        runner: Hook runner holding the model.
        layer: Decoder layer index where capture ends.
        ids: Padded input token ids ``[batch, seq]``.
        mask: Attention mask ``[batch, seq]`` matching ``ids``.
    """
    seen: dict[str, torch.Tensor] = {}

    def record_hidden(act):
        """Store detached CPU float32 MLP hidden activations.

        Args:
            act: Layer MLP hidden activations ``[batch, seq, d_mlp]``.
        """
        seen["hidden"] = act.detach().float().cpu()

    def record_residual(_module, _args, output):
        """Store the block output residual stream and stop the forward pass early.

        Args:
            _module: Hooked decoder block module.
            _args: Positional arguments passed to the block.
            output: Block output tensor or tuple whose first item is the residual tensor.
        """
        out = output[0] if isinstance(output, tuple) else output
        seen["residual"] = out.detach().float().cpu()
        raise _StopForward

    # Always remove the residual hook because _StopForward aborts the pass early.
    handle = runner.layers[layer].register_forward_hook(record_residual)
    try:
        with runner.hooks({layer: record_hidden}), suppress(_StopForward):
            runner.forward({"input_ids": ids.to(runner.device), "attention_mask": mask})
    finally:
        handle.remove()
    return seen


def neuron_score(
    train: TokenSet,
    test: TokenSet,
    neuron: int,
    pole: Pole,
    line: float,
    rank: int,
    draws: Draws = (),
) -> NeuronScore:
    """Score one neuron pole as a probe for the concept, fitted and at the protocol's line.

    Args:
        train: Training token activations and labels.
        test: Held-out token activations and labels.
        neuron: Index of the audited neuron in the MLP hidden layer.
        pole: Neuron pole sign to measure.
        line: Activation line used to score fixed-threshold balanced accuracy.
        rank: 1-based separation rank of ``neuron`` across the layer.
        draws: Bootstrap resamples of the held-out tokens; empty for no intervals.

    Returns:
        :class:`NeuronScore` with fitted-threshold metrics and protocol-line metrics.

    Examples:
        >>> hidden = torch.tensor([[0.0], [2.0], [0.0], [2.0]])
        >>> labels = torch.tensor([False, True, False, True])
        >>> ts = TokenSet(hidden, torch.zeros(4, 1), labels, torch.arange(4))
        >>> score = neuron_score(ts, ts, neuron=0, pole="positive", line=1.0, rank=1)
        >>> (score.auroc, score.balanced_accuracy_at_line)
        (1.0, 1.0)
    """
    strength = [pole_strength(s.hidden[:, neuron], pole) for s in (train, test)]
    score = held_out_score(strength[0], train.labels, strength[1], test.labels, draws)

    # A review reads the pole at the line with no fitted cut, so score it there too.
    def at_line(s: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
        """The balanced accuracy and the recall when the line is the cut.

        Args:
            s: The pole's strengths.
            y: The labels.
        """
        active = s >= line
        return balanced_accuracy(active, y), float(active[y].float().mean())

    names = ("balanced_accuracy_at_line", "recall_at_line")
    held = test.labels
    return NeuronScore(
        **score.model_dump(),
        **with_intervals(at_line, names, strength[1], held, draws),
        false_positive_rate_at_line=float((strength[1][~held] >= line).float().mean()),
        line=line,
        rank=rank,
    )


def split_documents(wins: Sequence[Window], test_share: float, seed: int):
    """Hold out a share of the documents (never a window of a training document).

    Args:
        wins: Labelled token windows across all documents.
        test_share: Fraction of documents assigned to the held-out split.
        seed: Random seed used to shuffle document ids before splitting.

    Returns:
        Tuple ``(train_windows, test_windows)`` partitioned by document index.

    Examples:
        >>> wins = [Window([1, 2], [False, True], d) for d in range(4)]
        >>> train, test = split_documents(wins, test_share=0.25, seed=0)
        >>> (len(train), len(test))
        (3, 1)
    """
    docs = sorted({w.document for w in wins})
    random.Random(seed).shuffle(docs)
    held = set(docs[: max(1, round(len(docs) * test_share))])
    return [w for w in wins if w.document not in held], [w for w in wins if w.document in held]


def token_sets(
    runner: NeuronHookRunner,
    wins: tuple[Sequence[Window], Sequence[Window]],
    layer: int,
    caps: tuple[int, int],
    seed: int,
) -> tuple[list[list[list[int]]], list[TokenSet]]:
    """Choose and collect the training and held-out tokens.

    Args:
        runner: The model.
        wins: The (training, held-out) windows.
        layer: The layer to read.
        caps: The most (positive, negative) tokens to keep from each.
        seed: The training set's sampling seed; the held-out set uses ``seed + 1``.

    Returns:
        The kept positions of each and their token sets, training first.

    Raises:
        ValueError: Either set holds only one class.
    """
    keeps, sets = [], []
    for i, (name, group) in enumerate(zip(("training", "held-out"), wins, strict=True)):
        keeps.append(choose_tokens(group, *caps, seed + i))
        sets.append(collect(runner, group, keeps[-1], layer))
        if 0 in sets[-1].counts:
            raise ValueError(f"the {name} tokens hold only one class: {sets[-1].counts}")
    return keeps, sets


def compare(
    runner: NeuronHookRunner,
    submission,
    train_wins: Sequence[Window],
    test_wins: Sequence[Window],
    *,
    max_positive: int,
    max_negative: int,
    seed: int,
    l2: float = DEFAULT_L2,
    intervene: bool = False,
    resamples: int = BOOTSTRAP_RESAMPLES,
    n_random: int = RANDOM_DIRECTIONS,
) -> dict:
    """Every score of :class:`ProbeComparison` except what names the labels.

    Each held-out score gets an interval over ``resamples`` bootstrap resamples of the
    held-out documents, seeded by ``seed``. With ``intervene``, it also runs
    ``probe_steering.residual_tests``, with ``n_random`` random directions as the control.

    Args:
        runner: Hook runner holding the model and tokenizer.
        submission: Audited unit submission identifying the layer, neuron, pole, and peak.
        train_wins: Labelled token windows used to fit probes and thresholds.
        test_wins: Held-out labelled token windows used to evaluate probes.
        max_positive: Maximum positive tokens sampled per split.
        max_negative: Maximum negative tokens sampled per split.
        seed: Random seed controlling token sampling.
        l2: L2 penalty weight for logistic probes.
        intervene: Also run residual steering control tests when ``True``.
        resamples: Bootstrap resamples of the held-out documents for each interval.
        n_random: Number of random control directions used when ``intervene`` is ``True``.

    Returns:
        Dictionary of probe comparison metrics, neuron score, site probes, sparse curve, and
        optional causal steering tests.
    """
    ident = submission.identifier
    layer, neuron, pole = ident.layer, ident.neuron_idx, ident.pole
    wins = (train_wins, test_wins)
    keeps, sets = token_sets(runner, wins, layer, (max_positive, max_negative), seed)
    train, test = sets
    sign = 1.0 if pole == "positive" else -1.0
    basis = sign * torch.nn.functional.one_hot(torch.tensor(neuron), train.hidden.shape[1])
    write = sign * runner.neuron_write_direction(layer, neuron).float().cpu()
    y, yt = train.labels, test.labels
    draws = bootstrap_draws(test.documents, yt, resamples, seed)
    fitted, hidden = fit_probes(train.residual, y, l2), fit_probes(train.hidden, y, l2)
    sites = [
        site_probes("mlp_hidden", train.hidden, y, test.hidden, yt, basis, hidden, draws),
        site_probes("residual", train.residual, y, test.residual, yt, write, fitted, draws),
    ]
    sparse, rank = sparse_curve(train.hidden, y, test.hidden, yt, neuron, l2, draws=draws)
    line = ACTIVATION_THRESHOLD * submission.max_activation
    causal = None
    if intervene:  # imported here: probe_steering imports this module
        from openinterpretability.harness.scoring.probe_steering import residual_tests

        causal = residual_tests(runner, layer, fitted, write, wins, keeps, sets, n_random)
    (train_pos, train_neg), (test_pos, test_neg) = train.counts, test.counts
    return {
        "slug": ident.slug,
        "explanation": submission.natural_language_explanation,
        "seed": seed,
        "l2": l2,
        "train_positive": train_pos,
        "train_negative": train_neg,
        "test_positive": test_pos,
        "test_negative": test_neg,
        "bootstrap_resamples": resamples,
        "neuron": neuron_score(train, test, neuron, pole, line, rank, draws),
        "sites": sites,
        "sparse": sparse,
        "neurons_needed": neurons_needed(sparse, sites[0]),
        "causal": causal,
    }
