"""Concept probes: label files, full sparse curves, and refused one-class token sets."""

import pytest
import torch

from openinterpretability.core.analysis.probing import ProbeScore, SiteProbes, SparsePoint
from openinterpretability.core.schemas import NeuronIdentifier
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.scoring.probe_scores import (
    bootstrap_draws,
    interval,
    recall_at_fpr,
)
from openinterpretability.harness.scoring.probing import (
    Window,
    compare,
    fit_threshold,
    held_out_score,
    neurons_needed,
    read_labels,
    sparse_curve,
)
from tests.conftest import N_LAYERS
from tests.test_probing import OffsetTokenizer, planted


def test_read_labels_skips_blank_lines(tmp_path):
    path = tmp_path / "labels.jsonl"
    path.write_text('{"text": "ab", "spans": [[0, 1]]}\n\n{"text": "cd"}\n')
    assert read_labels(path) == [("ab", [(0, 1)]), ("cd", [])]

    seen_encoding = []

    class RecordingPath:
        def read_text(self, *, encoding):
            seen_encoding.append(encoding)
            return '{"text": "xy"}\n'

    assert read_labels(RecordingPath()) == [("xy", [])]
    assert seen_encoding == ["utf-8"]


def test_a_sparse_curve_within_the_width_has_a_point_for_every_k():
    (x, y), (xt, yt) = planted(), planted(seed=1)
    points, rank = sparse_curve(x, y, xt, yt, neuron=7, l2=1e-3, ks=(1, 3))
    assert rank == 1 and [p.k for p in points] == [1, 3]


def _score(ba):
    return ProbeScore(balanced_accuracy=ba, auroc=ba)


def _dense(ba):
    return SiteProbes(site="mlp_hidden", width=4, logistic=_score(ba), mass_mean=_score(0.5),
                      logistic_cosine=0.0, mass_mean_cosine=0.0)  # fmt: skip


def test_neurons_needed_is_the_first_k_near_the_dense_probe_or_none():
    points = [SparsePoint(k=k, score=_score(ba), includes_neuron=True)
              for k, ba in ((1, 0.6), (4, 0.96))]  # fmt: skip
    assert neurons_needed(points, _dense(0.96)) == 4
    assert neurons_needed(points[:1], _dense(0.96)) is None


def test_compare_refuses_training_tokens_of_one_class(toy_model, submission):
    runner = NeuronHookRunner(toy_model, OffsetTokenizer())
    ident = NeuronIdentifier(model_name="toy", layer=N_LAYERS - 1, neuron_idx=3, pole="positive")
    sub = submission.model_copy(update={"identifier": ident})
    train = [Window([1, 2, 3, 4], [False] * 4, 0)]
    test = [Window([5, 6, 7], [False, True, False], 1)]
    with pytest.raises(ValueError, match=r"the training tokens hold only one class: \(0, 3\)"):
        compare(runner, sub, train, test, max_positive=10, max_negative=10, seed=0)


def test_recall_at_fpr_counts_positives_strictly_above_the_cut():
    neg = torch.arange(100, dtype=torch.float32)  # 0..99: one negative may pass at 1%
    scores = torch.cat([neg, torch.tensor([98.0, 98.5, 99.5])])
    labels = torch.cat([torch.zeros(100, dtype=torch.bool), torch.ones(3, dtype=torch.bool)])
    assert recall_at_fpr(scores, labels) == pytest.approx(2 / 3)  # the cut is 98
    assert recall_at_fpr(scores, labels, fpr=0.0) == pytest.approx(1 / 3)  # the cut is 99
    tied = torch.tensor([0.0] * 100 + [0.0, 1.0])  # ties at the cut never count
    assert recall_at_fpr(tied, labels[:102]) == pytest.approx(0.5)


def _documents(n_docs, positive_docs):
    documents = torch.arange(n_docs).repeat_interleave(2)
    labels = torch.tensor([d in positive_docs for d in documents.tolist()])
    return documents, labels


def test_bootstrap_draws_whole_documents_and_redraws_one_class_resamples():
    documents, labels = _documents(4, {0})
    draws = bootstrap_draws(documents, labels, resamples=30, seed=0)
    assert len(draws) == 30
    for idx in draws:
        assert 0 < int(labels[idx].sum()) < len(idx)
        assert len(idx) == 8  # four documents of two tokens each
        assert torch.equal(documents[idx][::2], documents[idx][1::2])  # whole documents
    again = bootstrap_draws(documents, labels, resamples=30, seed=0)
    assert all(torch.equal(a, b) for a, b in zip(draws, again, strict=True))


def test_bootstrap_draws_gives_up_when_too_few_resamples_hold_both_classes(monkeypatch):
    monkeypatch.setattr(
        "openinterpretability.harness.scoring.probe_scores.MAX_DRAWS_PER_RESAMPLE", 1
    )
    documents, labels = _documents(20, {0})
    with pytest.raises(ValueError, match=r"only \d+ of 50 bootstrap resamples held both"):
        bootstrap_draws(documents, labels, resamples=50, seed=0)


def test_interval_is_the_central_95_percent():
    got = interval([i / 100 for i in range(101)])
    assert (got.low, got.high) == (pytest.approx(0.025), pytest.approx(0.975))


def test_held_out_scores_have_intervals_only_with_draws():
    (x, y), (xt, yt) = planted(), planted(seed=1)
    plain = held_out_score(-x[:, 7], y, -xt[:, 7], yt)
    assert plain.recall_at_low_fpr is not None and plain.auroc_interval is None
    draws = [torch.arange(len(yt))] * 3 + [torch.arange(len(yt) // 2)]
    score = held_out_score(-x[:, 7], y, -xt[:, 7], yt, draws)
    for name in ("balanced_accuracy", "auroc", "recall_at_low_fpr"):
        ci = getattr(score, f"{name}_interval")
        assert ci.low <= getattr(score, name) <= ci.high
    same = held_out_score(-x[:, 7], y, -xt[:, 7], yt, [torch.arange(len(yt))] * 2)
    assert same.balanced_accuracy_interval.low == same.balanced_accuracy_interval.high
    assert same.balanced_accuracy_interval.low == pytest.approx(same.balanced_accuracy)


def test_neuron_score_reads_recall_and_false_positives_at_the_line():
    from openinterpretability.harness.scoring.probing import TokenSet, neuron_score

    def tokens(values, labels):
        hidden = torch.zeros(len(values), 2)
        hidden[:, 1] = torch.tensor(values)
        return TokenSet(hidden, hidden, torch.tensor(labels), torch.arange(len(values)))

    train = tokens([0.0, 0.0, 2.0, 2.0], [False, False, True, True])
    test = tokens([0.0, 1.0, 0.5, 2.0, 0.0], [False, False, True, True, False])
    got = neuron_score(train, test, 1, "positive", line=1.0, rank=1, draws=[torch.arange(5)])
    assert got.recall_at_line == 0.5 and got.false_positive_rate_at_line == pytest.approx(1 / 3)
    assert got.balanced_accuracy_at_line == pytest.approx((0.5 + 2 / 3) / 2)
    assert got.recall_at_line_interval.low == got.recall_at_line_interval.high == 0.5


def test_fit_threshold_maximises_balanced_accuracy_not_unnormalised_tpr():
    scores = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    labels = torch.tensor([True, False, False, True, True, True])
    assert fit_threshold(scores, labels) == pytest.approx(3.0)
