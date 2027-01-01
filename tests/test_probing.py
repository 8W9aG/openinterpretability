import json

import pytest
import torch
from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.core.analysis.probing import ProbeComparison
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.scoring.probing import (
    Window,
    auroc,
    balanced_accuracy,
    choose_tokens,
    collect,
    fit_threshold,
    label_tokens,
    mass_mean,
    sparse_curve,
    windows,
)
from tests.conftest import N_LAYERS, FakeTokenizer


class OffsetTokenizer(FakeTokenizer):
    """The toy character tokenizer, with the offsets a fast tokenizer returns."""

    pad_token_id = 0

    def __call__(self, texts, return_tensors=None, padding=True, **kwargs):
        if kwargs.get("return_offsets_mapping"):
            return {
                "input_ids": [self._id(c) for c in texts],
                "offset_mapping": [(i, i + 1) for i in range(len(texts))],
            }
        return super().__call__(texts, return_tensors, padding)


def test_tokens_overlapping_a_span_are_positive():
    ids, labels = label_tokens(OffsetTokenizer(), "abcdef", [(1, 3), (5, 6)])
    assert len(ids) == 6
    assert labels == [False, True, True, False, False, True]


def test_windows_drop_lone_tokens_and_choose_skips_first_positions():
    rows = [("abcde", [(0, 5)]), ("xy", [])]
    wins = windows(OffsetTokenizer(), rows, window_tokens=2)
    assert [(len(w.ids), w.document) for w in wins] == [(2, 0), (2, 0), (2, 1)]  # 'e' dropped
    keep = choose_tokens(wins, max_positive=10, max_negative=10, seed=0)
    assert keep == [[1], [1], [1]]
    assert sum(map(len, choose_tokens(wins, max_positive=1, max_negative=0, seed=0))) == 1


def test_auroc_counts_ties_half_and_threshold_maximises_balanced_accuracy():
    labels = torch.tensor([True, True, False, False])
    assert auroc(torch.tensor([0.0, 0.0, 0.0, 0.0]), labels) == pytest.approx(0.5)
    assert auroc(torch.tensor([2.0, 1.0, 1.0, 0.0]), labels) == pytest.approx(0.875)
    scores = torch.tensor([3.0, 2.0, 1.0, 0.0])
    assert fit_threshold(scores, labels) == 2.0
    assert balanced_accuracy(scores >= 2.0, labels) == 1.0


def planted(n=400, d=20, column=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.rand(n, generator=g) < 0.3
    x = torch.randn(n, d, generator=g)
    x[:, column] -= 4.0 * y  # the concept lives in one coordinate, negatively
    return x, y


def test_a_planted_neuron_ranks_first_and_one_neuron_suffices():
    (x, y), (xt, yt) = planted(), planted(seed=1)
    points, rank = sparse_curve(x, y, xt, yt, neuron=7, l2=1e-3, ks=(1, 2, 64))
    assert rank == 1
    assert [p.k for p in points] == [1, 2]  # k above the width is skipped
    assert points[0].includes_neuron and points[0].score.balanced_accuracy > 0.95
    d = mass_mean(x, y)
    assert d[7] < 0 and d[7].abs() / d.norm() > 0.9


def test_collect_reads_hidden_and_residual_at_kept_positions(toy_model):
    runner = NeuronHookRunner(toy_model, OffsetTokenizer())
    layer = 1
    wins = [Window([1, 2, 3, 4], [False, True, False, True], 0), Window([5, 6], [False, True], 1)]
    got = collect(runner, wins, [[1, 3], [1]], layer)
    _, cache = runner.run_with_cache(torch.tensor([[1, 2, 3, 4]]), [layer])
    assert torch.allclose(got.hidden[:2], cache[layer][0, [1, 3]])
    with torch.no_grad():
        x = toy_model.embed(torch.tensor([[5, 6]]))
        for block in toy_model.model.layers[: layer + 1]:
            x = block(x)
    assert torch.allclose(got.residual[2], x[0, 1])
    assert got.labels.tolist() == [True, True, True]
    assert got.documents.tolist() == [0, 0, 1]


def test_probe_compare_writes_a_report(tmp_path, monkeypatch, toy_model, submission):
    from openinterpretability.core.schemas import AuditRecord, NeuronIdentifier

    runner = NeuronHookRunner(toy_model, OffsetTokenizer())
    monkeypatch.setattr("openinterpretability.cli._load_runner", lambda *_a, **_k: runner)
    ident = NeuronIdentifier(model_name="toy", layer=N_LAYERS - 1, neuron_idx=3, pole="positive")
    record = tmp_path / "record.json"
    sub = submission.model_copy(update={"identifier": ident})
    record.write_text(AuditRecord(submission=sub).model_dump_json())
    texts = ["abcabcxyz" * 4, "zyxcba" * 5, "aaabbbccc" * 3, "xxyyzz" * 6] * 3
    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        "".join(
            json.dumps({"text": t, "spans": [[i, i + 1] for i, c in enumerate(t) if c == "a"]})
            + "\n"
            for t in texts
        )
    )
    out = tmp_path / "report.json"
    args = ["probe-compare", "--record", str(record), "--train", str(labels)]
    args += ["--concept", "the letter a", "--window-tokens", "8", "--out", str(out)]
    result = CliRunner().invoke(cli, [*args, "--resamples", "20"])
    assert result.exit_code == 0, result.output
    report = ProbeComparison.model_validate_json(out.read_text())
    assert report.split == "document" and report.slug == ident.slug
    assert report.bootstrap_resamples == 20 and report.thin
    assert f"thin: {report.test_positive} held-out positives, fewer than 50" in result.output
    n = report.neuron
    assert n.balanced_accuracy_interval.low <= n.balanced_accuracy_interval.high
    assert n.recall_at_line_interval is not None and n.recall_at_low_fpr_interval is not None
    assert n.recall_at_line is not None and n.false_positive_rate_at_line is not None
    assert all(p.score.auroc_interval is not None for p in report.sparse)
    assert [s.site for s in report.sites] == ["mlp_hidden", "residual"]
    assert report.neuron.line == pytest.approx(0.25 * sub.max_activation)
    # "a" is one token id, so the hidden layer separates it perfectly
    assert report.sites[0].logistic.balanced_accuracy == pytest.approx(1.0)


def test_a_concept_source_names_its_dataset_commit_label_and_counts():
    from openinterpretability.core.analysis.probing import ConceptSource

    source = ConceptSource(
        preset="conll2003-ner",
        dataset="eriktks/conll2003",
        revision="0123456789abcdef",
        files="test/*.parquet",
        column="ner_tags",
        label="PER",
        level="token",
        documents=10,
        positive_documents=4,
        spans=7,
        seed=0,
        max_chars=500,
        sha256="0" * 64,
    )
    assert str(source) == (
        "eriktks/conll2003@01234567 (test/*.parquet, ner_tags = PER: 7 spans in 4 of 10 docs)"
    )


def test_edits_project_out_add_and_subtract_one_unit_direction():
    from openinterpretability.harness.scoring.probe_steering import edits

    unit = torch.tensor([0.6, 0.8])
    fns = edits(unit, size=2.0)
    x = torch.tensor([[3.0, 1.0]], dtype=torch.float64)
    cut = fns["termination"](x)
    assert cut.dtype == torch.float64
    assert float(cut[0] @ unit.double()) == pytest.approx(0.0, abs=1e-6)
    assert torch.allclose(fns["raise"](x), x + 2.0 * unit.double())
    assert torch.allclose(fns["lower"](x), x - 2.0 * unit.double())


def test_an_edit_replaces_a_tuple_output_first_item_only():
    from openinterpretability.harness.scoring.probe_steering import _replace_output

    hook = _replace_output(lambda x: x + 1)
    extra = object()
    out = hook(None, None, (torch.zeros(2), extra))
    assert torch.equal(out[0], torch.ones(2)) and out[1] is extra
    assert torch.equal(hook(None, None, torch.zeros(2)), torch.ones(2))


def test_an_edit_before_the_last_block_changes_the_readout_and_kl(toy_model):
    from openinterpretability.harness.scoring.probe_steering import readout_scores

    runner = NeuronHookRunner(toy_model, OffsetTokenizer())
    wins = [Window([1, 2, 3, 4], [False, True, False, True], 0)]
    keep = [[1, 2, 3]]
    readout = torch.ones(8)
    got = readout_scores(
        runner, wins, keep, 0, readout, {"none": lambda x: x, "big": lambda x: x + 5.0}
    )
    clean, kl_none, next_none = got["none"]
    assert torch.allclose(clean, got["clean"].scores) and kl_none == pytest.approx(0.0, abs=1e-6)
    with torch.no_grad():
        x = toy_model.embed(torch.tensor([[1, 2, 3, 4]]))
        for block in toy_model.model.layers:
            x = block(x)
        logp = toy_model.lm_head(x)[0].log_softmax(-1)
    assert torch.allclose(got["clean"].scores, x[0, [1, 2, 3]] @ readout, atol=1e-5)
    # The next token of positions 1 and 2 is in the window; position 3 is the window's last.
    want = torch.tensor([float(logp[1, 3]), float(logp[2, 4]), float("nan")])
    assert torch.allclose(got["clean"].next_logp, want, atol=1e-5, equal_nan=True)
    assert torch.allclose(next_none, want, atol=1e-5, equal_nan=True)
    big, kl_big, next_big = got["big"]
    assert not torch.allclose(big, got["clean"].scores) and kl_big > 0
    assert not torch.allclose(next_big[:2], want[:2]) and next_big[2].isnan()
    assert got["clean"].kl == 0.0  # the clean run has no KL of its own


def test_next_token_shift_is_none_without_a_next_token_in_a_class():
    from openinterpretability.harness.scoring.probe_steering import next_token_shift

    nan = float("nan")
    clean, edited = torch.tensor([-1.0, nan, -2.0]), torch.tensor([-1.5, nan, -2.0])
    shift = next_token_shift(clean, edited, torch.tensor([True, True, False]))
    assert (shift.positive, shift.negative) == (-0.5, 0.0)
    assert next_token_shift(clean, edited, torch.tensor([False, True, False])) is None
    assert next_token_shift(clean, edited, torch.tensor([True, True, True])) is None


def test_random_directions_are_seeded_unit_vectors():
    from openinterpretability.harness.scoring.probe_steering import random_directions

    got = random_directions(16, [0, 1, 2])
    assert list(got) == ["random:0", "random:1", "random:2"]
    for v in got.values():
        assert v.shape == (16,) and float(v.norm()) == pytest.approx(1.0)
    assert not torch.allclose(got["random:0"], got["random:1"])
    assert torch.equal(got["random:2"], random_directions(16, [2])["random:2"])
    assert random_directions(16, []) == {}


def test_covariance_directions_follow_the_activations_spread():
    """Each draw is a seeded unit vector in the span of the centred activations."""
    from openinterpretability.harness.scoring.probe_steering import covariance_directions

    gen = torch.Generator().manual_seed(0)
    # 200 tokens that vary along two axes only, around a large mean on a third axis.
    x = torch.zeros(200, 8)
    x[:, 0] = 10.0 * torch.randn(200, generator=gen)
    x[:, 1] = 0.1 * torch.randn(200, generator=gen)
    x[:, 2] = 50.0
    got = covariance_directions(x.double(), [0, 1, 2])
    assert list(got) == ["random_cov:0", "random_cov:1", "random_cov:2"]
    for v in got.values():
        assert v.dtype == torch.float32 and float(v.norm()) == pytest.approx(1.0)
        # The mean is taken out, so nothing points along the constant axis or the still ones.
        assert float(v[2:].abs().max()) < 1e-5
        # The high-variance axis holds almost all of the direction.
        assert abs(float(v[0])) > 0.99
    assert not torch.equal(got["random_cov:0"], got["random_cov:1"])
    assert torch.equal(got["random_cov:2"], covariance_directions(x, [2])["random_cov:2"])
    assert covariance_directions(x, []) == {}


def test_residual_tests_draw_the_covariance_control_from_the_training_tokens(monkeypatch):
    """The covariance control follows the training set's spread, not the held-out set's."""
    from openinterpretability.harness.scoring import probe_steering
    from openinterpretability.harness.scoring.probing import TokenSet

    seen = {}
    monkeypatch.setattr(
        probe_steering, "causal_tests", lambda *a, **k: seen.update(a[2]) or "tests"
    )
    gen = torch.Generator().manual_seed(0)

    def tokens(axis: int) -> TokenSet:
        x = torch.zeros(50, 4)
        x[:, axis] = torch.randn(50, generator=gen)
        return TokenSet(x, x, torch.zeros(50, dtype=torch.bool), torch.zeros(50))

    d = torch.tensor([0.0, 0.0, 3.0, 0.0])
    got = probe_steering.residual_tests(
        None, 0, (d, None, d), d, ([], []), ([], []), [tokens(0), tokens(1)], n_random=1
    )
    assert got == "tests"
    assert list(seen) == ["mass_mean", "logistic", "pole", "random:0", "random_cov:0"]
    assert abs(float(seen["random_cov:0"][0])) == pytest.approx(1.0)


def test_next_logp_reads_token_zero_and_marks_no_next_token():
    from openinterpretability.harness.scoring.probe_gradients import _next_logp

    logp = torch.tensor([[-1.0, -2.0], [-3.0, -4.0], [-5.0, -6.0]])
    got = _next_logp(logp, torch.tensor([0, 1, -1]))
    assert got[:2].tolist() == [-1.0, -4.0] and got[2].isnan()


def test_direction_effect_shares_are_of_the_right_class():
    from openinterpretability.harness.scoring.probe_steering import Measured, direction_effect

    t, lp = torch.tensor, torch.tensor([-1.0, -1.0])
    got = {"clean": Measured(t([4.0, 0.0]), 0.0, lp)}
    got["pole:termination"] = Measured(t([1.0, -2.0]), 0.1, lp)
    got["pole:raise"] = Measured(t([9.0, 1.0]), 0.2, lp)
    got["pole:lower"] = Measured(t([3.0, 7.0]), 0.3, lp)
    e = direction_effect("pole", t([1.0, 0.0]), t([1.0, 0.0]), got, t([True, False]))
    assert (e.direction, e.seed) == ("pole", None)
    assert (e.termination_gap, e.raise_shift, e.lower_shift) == (0.75, 0.25, 0.25)


class TupleBlock(torch.nn.Module):
    """A toy block that returns a tuple, as Hugging Face blocks do."""

    def __init__(self, block):
        super().__init__()
        self.mlp = block.mlp

    def forward(self, x):
        return (x + self.mlp(x), None)


class TupleModel(torch.nn.Module):
    """The toy model with blocks that return tuples."""

    def __init__(self, model):
        super().__init__()
        self.embed, self.lm_head = model.embed, model.lm_head
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList(TupleBlock(b) for b in model.model.layers)

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, attention_mask=None):
        from types import SimpleNamespace

        x = self.embed(input_ids)
        for block in self.model.layers:
            x = block(x)[0]
        return SimpleNamespace(logits=self.lm_head(x))


def test_readout_scores_read_blocks_that_return_tuples(toy_model):
    """Hugging Face blocks return a tuple whose first item is the hidden state."""
    from openinterpretability.harness.scoring.probe_steering import readout_scores

    wins = [Window([1, 2, 3, 4], [False, True, False, True], 0)]
    args = (wins, [[1, 2, 3]], 0, torch.ones(8), {"big": lambda x: x + 5.0})
    plain = readout_scores(NeuronHookRunner(toy_model, OffsetTokenizer()), *args)
    tupled = readout_scores(NeuronHookRunner(TupleModel(toy_model), OffsetTokenizer()), *args)
    for name in ("clean", "big"):
        assert torch.allclose(plain[name].scores, tupled[name].scores, atol=1e-6)
        assert plain[name].kl == pytest.approx(tupled[name].kl, abs=1e-6)


GRAD_WINS = [
    Window([1, 2, 3, 4, 5, 6], [False, True, False, True, True, False], 0),
    Window([6, 5, 4, 3, 2, 1], [True, False, False, True, False, True], 1),
    Window([2, 4, 6, 1, 3, 5], [False, False, True, True, False, True], 2),
]
GRAD_KEEP = [[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5]]


def _means(got, labels):
    """The four measures of :class:`Gradients` that steering moves, from one run."""
    has = ~got.next_logp.isnan()
    return (
        float(got.next_logp[has & labels].mean()),
        float(got.next_logp[has & ~labels].mean()),
        float(got.scores[labels].mean()),
        float(got.scores[~labels].mean()),
    )


@pytest.mark.parametrize("tupled", [False, True])
def test_outcome_gradients_match_finite_differences(toy_model, tupled):
    """Each gradient predicts the change of its measure under a small step on every token."""
    from openinterpretability.harness.scoring.probe_gradients import outcome_gradients
    from openinterpretability.harness.scoring.probe_steering import readout_scores

    torch.set_default_dtype(torch.float64)
    try:
        model = (TupleModel(toy_model) if tupled else toy_model).double()
        runner = NeuronHookRunner(model, OffsetTokenizer())
        readout = torch.randn(8, generator=torch.Generator().manual_seed(1), dtype=torch.float32)
        grads = outcome_gradients(runner, 0, GRAD_WINS, GRAD_KEEP, readout, batch_size=2)
        v = torch.randn(8, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
        eps = 1e-3  # the runs return float32, so a smaller step loses the change in rounding
        got = readout_scores(
            runner, GRAD_WINS, GRAD_KEEP, 0, readout,
            {"up": lambda x: x + eps * v.to(x.dtype), "down": lambda x: x - eps * v.to(x.dtype)},
        )  # fmt: skip
    finally:
        torch.set_default_dtype(torch.float32)
    labels = torch.tensor(
        [w.labels[i] for w, k in zip(GRAD_WINS, GRAD_KEEP, strict=True) for i in k]
    )
    up, down = _means(got["up"], labels), _means(got["down"], labels)
    slopes = [(a - b) / (2 * eps) for a, b in zip(up, down, strict=True)]
    want = [
        grads.next_positive,
        grads.next_negative,
        grads.readout_positive,
        grads.readout_negative,
    ]
    for slope, g in zip(slopes, want, strict=True):
        assert float(g.double() @ v) == pytest.approx(slope, rel=1e-2, abs=1e-5)
        assert g.dtype == torch.float32 and float(g.norm()) > 0


def test_outcome_gradients_split_the_positives_by_document(toy_model):
    """The even and odd documents' gradients are the means over their own positives."""
    from openinterpretability.harness.scoring.probe_gradients import outcome_gradients

    runner = NeuronHookRunner(toy_model, OffsetTokenizer())
    readout = torch.ones(8)
    both = outcome_gradients(runner, 1, GRAD_WINS, GRAD_KEEP, readout)
    even = outcome_gradients(runner, 1, GRAD_WINS[::2], GRAD_KEEP[::2], readout)
    odd = outcome_gradients(runner, 1, GRAD_WINS[1:2], GRAD_KEEP[1:2], readout)
    assert torch.allclose(both.next_even, even.next_positive, atol=1e-6)
    assert torch.allclose(both.next_odd, odd.next_positive, atol=1e-6)
    assert torch.allclose(odd.next_even, torch.zeros(8))  # no even document: zero, not NaN
    # Positives with a next token. Even documents: 5 (window 0: 1, 3, 4; window 2: 2, 3).
    # The odd document: 2 (positions 0 and 3). Position 5 ends its window.
    mixed = (5 * both.next_even + 2 * both.next_odd) / 7
    assert torch.allclose(both.next_positive, mixed, atol=1e-6)


def test_batches_pad_and_mask_each_window():
    """A short window gets pad ids and a mask of 0 after its own tokens, 1 on them."""
    from types import SimpleNamespace

    from openinterpretability.harness.scoring.probe_gradients import _batches

    runner = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=9))
    wins = [Window([1, 2, 3], [False] * 3, 0), Window([4], [True], 1)]
    ((batch, ids, mask, rows, cols),) = _batches(runner, [(wins[0], [0, 2]), (wins[1], [0])], 4)
    assert ids.tolist() == [[1, 2, 3], [4, 9, 9]]
    assert mask.tolist() == [[1, 1, 1], [1, 0, 0]]
    assert (rows, cols) == ([0, 0, 1], [0, 2, 0]) and batch[1][0] is wins[1]
    runner.tokenizer.pad_token_id = None  # no pad token: pad with id 0
    assert next(_batches(runner, [(wins[1], [0]), (wins[0], [0])], 4))[1][0].tolist() == [4, 0, 0]


def test_outcome_sums_and_counts_split_by_class_and_document():
    from openinterpretability.harness.scoring.probe_gradients import _outcome_counts, _outcome_sums

    t, nan = torch.tensor, float("nan")
    labels = t([True, True, True, False, False, False])
    even = t([True, False, True, True, False, True])
    next_ids = t([5, 0, -1, 7, -1, -1])  # 0 is a token id too
    logp = t([-1.0, -2.0, nan, -4.0, nan, nan])
    scores = t([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    assert [float(s) for s in _outcome_sums(logp, scores, labels, even)] == [
        -1.0, -2.0, -4.0, 7.0, 56.0,
    ]  # fmt: skip
    assert _outcome_counts(next_ids, labels, even) == [1, 1, 1, 3, 3]


def test_outcome_gradients_are_means_over_the_tokens(toy_model):
    """At the last block the readout is linear in the edit: each token's gradient is the readout."""
    from openinterpretability.harness.scoring.probe_gradients import outcome_gradients

    runner = NeuronHookRunner(toy_model, OffsetTokenizer())
    readout = torch.arange(8.0)
    one = outcome_gradients(runner, N_LAYERS - 1, GRAD_WINS[:1], [[0]], readout)
    assert torch.allclose(one.readout_negative, readout)  # one token: its own gradient
    assert torch.allclose(one.readout_positive, torch.zeros(8))  # no positive: zero
    lone = outcome_gradients(runner, N_LAYERS - 1, GRAD_WINS[:1], [[1]], readout)
    assert torch.allclose(lone.next_positive, lone.next_even)  # one positive, of document 0
    assert lone.next_positive.abs().sum() > 0
    many = outcome_gradients(runner, N_LAYERS - 1, GRAD_WINS, GRAD_KEEP, readout)
    assert torch.allclose(many.readout_positive, readout)
    assert torch.allclose(many.readout_negative, readout)
