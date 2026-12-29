"""Tests for scripts/development_sva_circuit.py (#7186)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import development_sva_circuit as dsc
from development_sva_circuit import PairTask


class _FakeTokenizer:
    """Minimal deterministic tokenizer where every word is 1 token except two-token words."""

    def __init__(self):
        self._vocab: dict[str, int] = {}

    def _id(self, piece: str) -> int:
        if piece not in self._vocab:
            self._vocab[piece] = len(self._vocab)
        return self._vocab[piece]

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for word in text.strip().split():
            if word in dsc.TWO_TOKEN_WORDS:
                out.extend([self._id(word[:4]), self._id(word[4:])])
            else:
                out.append(self._id(word))
        return out


class _FakeRunner:
    """Minimal hook runner whose logits equal the sum of active MLP neurons."""

    def __init__(self, weights: list[torch.Tensor], base_bonus: float = 0.0):
        self.weights = weights  # per layer: [d_mlp] contribution to clean-corrupted logit diff
        self.n_layers = len(weights)
        self.device = torch.device("cpu")
        self.base_bonus = base_bonus
        self._hooks: dict[int, object] = {}

    def mlp_width(self, layer: int) -> int:
        return int(self.weights[layer].shape[0])

    def encode(self, payload: dict) -> dict:
        return payload

    def hooks(self, mlp_hooks: dict):
        runner = self

        class _Ctx:
            def __enter__(self):
                runner._hooks = dict(mlp_hooks)

            def __exit__(self, *_):
                runner._hooks = {}

        return _Ctx()

    def run_with_cache(self, payload: dict, layers: list[int]):
        ids = payload["input_ids"]
        batch, seq = ids.shape
        # Clean rows (first token == 1) activate neurons positively; corrupted rows (== 0) are 0.
        signal = (ids[:, :1] == 1).float().unsqueeze(-1)
        cache = {}
        for layer in layers:
            cache[layer] = signal.expand(batch, seq, self.mlp_width(layer)).clone()
        return None, cache

    def forward(self, payload: dict) -> torch.Tensor:
        ids = payload["input_ids"]
        batch, seq = ids.shape
        signal = (ids[:, :1] == 1).float().unsqueeze(-1)
        score = torch.full((batch,), self.base_bonus, dtype=torch.float32)
        for layer, w in enumerate(self.weights):
            act = signal.expand(batch, seq, len(w)).clone()
            if layer in self._hooks:
                act = self._hooks[layer](act)
            # Use the last position's weighted activation as the clean-minus-corrupted score.
            score = score + (act[:, -1, :] * w).sum(dim=-1)
        logits = torch.zeros(batch, seq, 4, dtype=torch.float32)
        logits[:, -1, 1] = score
        logits[:, -1, 0] = 0.0
        return logits


def _make_task(n: int = 4) -> SimpleNamespace:
    clean = torch.ones((n, 3), dtype=torch.long)
    corrupted = torch.zeros((n, 3), dtype=torch.long)
    sign = torch.ones((n,), dtype=torch.float32)
    return SimpleNamespace(
        clean=clean,
        corrupted=corrupted,
        sign=sign,
        metric=lambda logits, part=slice(None): (logits[:, -1, 1] - logits[:, -1, 0]) * sign[part],
    )


def test_negative_task_builders_produce_aligned_pairs():
    tok = _FakeTokenizer()
    tasks = dsc.build_negative_tasks(tok, n=6, seed=0)
    assert set(tasks) == {"names", "word_completion", "capitals", "gender", "antonyms"}
    for name, task in tasks.items():
        assert isinstance(task, PairTask), name
        assert task.clean.shape == task.corrupted.shape, name
        assert task.clean.shape[0] > 0, name
        assert not torch.equal(task.good, task.bad), name


def test_task_baselines_and_score_circuit_exact():
    runner = _FakeRunner([torch.tensor([3.0, 1.0, 0.0]), torch.tensor([2.0, 0.0, 0.0])])
    task = _make_task(4)
    # Mean of clean (1.0) and corrupted (0.0) is 0.5 at every neuron.
    means = [{0: torch.full((3, 3), 0.5), 1: torch.full((3, 3), 0.5)}]
    bases = dsc.task_baselines(runner, [task], means)
    assert bases[0]["full"] == pytest.approx(6.0)
    assert bases[0]["empty"] == pytest.approx(3.0)
    assert bases[0]["span"] == pytest.approx(3.0)
    assert bases[0]["accuracy"] == pytest.approx(1.0)

    # Keeping only (0, 0) (weight 3 out of 6) keeps half of the span.
    res = dsc.score_circuit(runner, [task], means, bases, [(0, 0)])
    assert res["faithfulness"] == pytest.approx(0.5)
    assert res["necessity"] == pytest.approx(0.5)
    assert res["completeness"] == pytest.approx(0.5)
    assert res["per_template_faithfulness"] == [0.5]
    assert res["per_template_necessity"] == [0.5]


def test_score_circuit_zero_span_returns_nan():
    runner = _FakeRunner([torch.zeros(2)])
    task = _make_task(2)
    means = [{0: torch.zeros(3, 2)}]
    bases = [{"full": 0.0, "empty": 0.0, "span": 0.0, "accuracy": 0.0}]
    res = dsc.score_circuit(runner, [task], means, bases, [(0, 0)])
    assert math.isnan(res["faithfulness"])
    assert math.isnan(res["necessity"])


def test_find_k50_bisects_exact_size_and_handles_no_pass():
    ranked = [(10 - i, 0, i) for i in range(10)]

    def eval_fn(neurons: list[tuple[int, int]]) -> dict:
        share = len(neurons) / 7.0
        return {"faithfulness": share, "completeness": 1.0 - share, "necessity": share}

    k50, scores, curve = dsc.find_k50(ranked, eval_fn, grid=(1, 2, 6, 10), target=0.5)
    # 3/7 = 0.428 < 0.5; 4/7 = 0.571 >= 0.5, so exact bisection must find k50 = 4.
    assert k50 == 4
    assert scores is not None
    assert scores["faithfulness"] == pytest.approx(4 / 7)
    assert [c["size"] for c in curve] == [1, 2, 6, 10]

    # When no size passes (for example, NaN scores), k50 is None.
    none_k, none_s, _ = dsc.find_k50(
        ranked,
        lambda _: {"faithfulness": math.nan, "completeness": math.nan, "necessity": math.nan},
        grid=(1, 5),
    )
    assert none_k is None
    assert none_s is None


def test_layer_matched_random_and_measure_null():
    widths = {0: 6, 1: 4}
    circuit = [(0, 0), (0, 1), (0, 2), (1, 0)]
    drawn = dsc.layer_matched_random(circuit, widths, seed=7)
    assert len(drawn) == 4
    assert len(set(drawn)) == 4
    assert sum(1 for layer, _ in drawn if layer == 0) == 3
    assert sum(1 for layer, _ in drawn if layer == 1) == 1
    assert drawn == dsc.layer_matched_random(circuit, widths, seed=7)

    runner = _FakeRunner([torch.tensor([4.0, 0.0, 0.0, 0.0]), torch.tensor([0.0, 0.0, 0.0, 0.0])])
    task = _make_task(2)
    means = [{0: torch.full((3, 4), 0.5), 1: torch.full((3, 4), 0.5)}]
    bases = dsc.task_baselines(runner, [task], means)
    necs, faiths = dsc.measure_null(runner, [task], means, bases, [(0, 0)], sets=8, seed=0)
    assert len(necs) == 8
    assert len(faiths) == 8
    assert necs == sorted(necs)
    assert faiths == sorted(faiths)


def test_measure_negatives_and_zero_span():
    runner = _FakeRunner([torch.tensor([2.0, 2.0])])
    active_task = PairTask([[1, 1, 1], [1, 1, 1]], [[0, 0, 0], [0, 0, 0]], [1, 1], [0, 0])
    flat_runner = _FakeRunner([torch.zeros(2)])
    res = dsc.measure_negatives(runner, {"t": active_task}, [(0, 0)])
    assert res["t"]["necessity"] == pytest.approx(0.5)
    assert res["t"]["span"] == pytest.approx(2.0)

    flat = dsc.measure_negatives(flat_runner, {"t": active_task}, [(0, 0)])
    assert flat["t"]["necessity"] is None


def test_overlap_metrics_and_add_overlaps():
    ov = dsc.overlap_metrics([(0, 1), (0, 2), (1, 0)], [(0, 1), (1, 0)], [(0, 1), (0, 2)])
    assert ov["shared_k50"] == 2
    assert ov["jaccard_k50"] == pytest.approx(2 / 3, abs=1e-4)
    assert ov["share_of_final"] == pytest.approx(1.0)
    assert ov["overlap_min"] == pytest.approx(1.0)
    assert ov["shared_fixed"] == 1
    assert ov["share_fixed"] == pytest.approx(0.5)

    empty = dsc.overlap_metrics([], [], [])
    assert empty == {
        "shared_k50": 0,
        "jaccard_k50": 0.0,
        "share_of_final": 0.0,
        "overlap_min": 0.0,
        "shared_fixed": 0,
        "share_fixed": 0.0,
    }

    rows = [
        {"step": 0, "neurons": [[0, 2]]},
        {"step": 10, "neurons": [[0, 1], [1, 0]]},
    ]
    ranked = {0: [(0, 2), (0, 1), (1, 0)], 10: [(0, 1), (1, 0), (0, 2)]}
    updated = dsc.add_overlaps(rows, ranked)
    assert updated[0]["shared_k50"] == 0
    assert updated[0]["shared_fixed"] == 1
    assert updated[1]["jaccard_k50"] == 1.0


def test_sva_figure_renders_from_checkpoint_rows():
    import figures_development_sva as fig_sva

    rows = [
        {"table": "checkpoint", "step": 128, "k50": 3266, "necessity": 0.99,
         "null_necessity_median": 0.5, "null_necessity_p95": 1.07},
        {"table": "checkpoint", "step": 512, "k50": 680, "necessity": 1.08,
         "null_necessity_median": 0.16, "null_necessity_p95": 0.22},
        {"table": "checkpoint", "step": 2000, "k50": 237, "necessity": 0.92,
         "null_necessity_median": 0.05, "null_necessity_p95": 0.095},
        {"table": "checkpoint", "step": 16000, "k50": 21, "necessity": 0.74,
         "null_necessity_median": 0.002, "null_necessity_p95": 0.0185},
        {"table": "checkpoint", "step": 143000, "k50": 2, "necessity": 0.56,
         "null_necessity_median": 0.0001, "null_necessity_p95": 0.0019},
    ]  # fmt: skip
    svg = fig_sva.figure(rows).render()
    assert "The agreement circuit shrinks from 680 neurons to 2 and beats its null" in svg
    assert "Minimal 50% circuit size (neurons)" in svg
    assert "null 95th pct." in svg
