"""``scripts/sva_circuit.py --per-pair`` ranks by the sum of per-pair |score| (#8880)."""

import importlib.util
import json
from contextlib import contextmanager
from pathlib import Path

import torch
from click.testing import CliRunner

import openinterpretability.cli

_SPEC = importlib.util.spec_from_file_location(
    "sva_circuit", Path(__file__).parents[1] / "scripts" / "sva_circuit.py"
)
sva = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sva)
pp = importlib.import_module("scripts.sva_per_pair")


class _Runner:
    """One layer, two neurons. The metric is the activation of neuron 0 times ``w``."""

    n_layers = 1

    def __init__(self):
        self.table = torch.tensor([[1.0, 2.0], [3.0, 5.0], [4.0, 1.0]])  # token → activations
        self.hook = None

    def mlp_width(self, layer):
        return 2

    def run_with_cache(self, inputs, layers):
        return None, {0: self.table[inputs["input_ids"]][:, None, :].reshape(-1, 1, 2)}

    def encode(self, inputs):
        return inputs

    @contextmanager
    def hooks(self, replace):
        self.hook = replace[0]
        yield
        self.hook = None

    def forward(self, inputs):
        act = self.table[inputs["input_ids"]].reshape(-1, 1, 2)
        return self.hook(act)


class _Task:
    """Two pairs: clean tokens 1 and 2, corrupted token 0. The metric is the signed neuron 0."""

    clean = torch.tensor([[1], [2]])
    corrupted = torch.tensor([[0], [0]])

    def metric(self, logits, part=slice(None)):
        return torch.tensor([1.0, -1.0])[part] * logits[:, 0, 0]


def test_signed_attribution_cancels_across_pairs_and_the_absolute_one_does_not():
    # Pair 1: delta 2, gradient +1 → +2. Pair 2: delta 3, gradient −1 → −3.
    absolute = {0: torch.zeros(2)}
    signed = sva.integrated_gradients(_Runner(), _Task(), steps=2, batch=2, absolute=absolute)

    assert torch.allclose(signed[0], torch.tensor([-1.0, 0.0]))
    assert torch.allclose(absolute[0], torch.tensor([5.0, 0.0]))


def test_per_pair_rows_count_the_neurons_shared_with_the_signed_ranking(monkeypatch):
    signed = [(0.9, 0, 0), (0.1, 0, 1), (0.0, 0, 2)]
    absolute = [(0.9, 0, 1), (0.8, 0, 0), (0.0, 0, 2)]
    monkeypatch.setattr(pp, "SIZES", (1, 2))
    monkeypatch.setattr(pp, "mean_activations", lambda runner, tasks: None)
    monkeypatch.setattr(pp, "rank_both", lambda *a, **k: (signed, absolute))
    monkeypatch.setattr(
        pp, "scores", lambda runner, tasks, means, top: {"faithfulness": len(top) / 10}
    )

    rows = pp.per_pair_rows(None, [], [], steps=1, train=1)

    assert rows == [
        {"table": "per_pair", "size": 1, "shared_with_signed": 0, "faithfulness": 0.1},
        {"table": "per_pair", "size": 2, "shared_with_signed": 2, "faithfulness": 0.2},
    ]


def test_rank_both_orders_the_neurons_by_each_score(monkeypatch):
    monkeypatch.setattr(pp, "TEMPLATES", ("a", "b", "c", "d"))

    signed, absolute = pp.rank_both(_Runner(), [_Task()] * 4, steps=2, train=2)

    assert signed == [(-0.5, 0, 0), (0.0, 0, 1)]
    assert absolute == [(2.5, 0, 0), (0.0, 0, 1)]


def test_main_replaces_the_per_pair_rows_and_keeps_the_others(monkeypatch, tmp_path):
    out = tmp_path / "rows.jsonl"
    out.write_text('{"table": "curve", "size": 1}\n{"table": "per_pair", "size": 99}\n')
    monkeypatch.setattr(openinterpretability.cli, "_load_runner", lambda *a: "runner")
    monkeypatch.setattr(pp, "build_tasks", lambda runner, train, held_out, seed: (["t"], ["h"]))
    monkeypatch.setattr(
        pp,
        "per_pair_rows",
        lambda runner, train, test, steps, n: [{"table": "per_pair", "size": 1}],
    )

    result = CliRunner().invoke(pp.main, ["--out", str(out)])

    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows == [{"table": "curve", "size": 1}, {"table": "per_pair", "size": 1}]
