"""The measures of where float32 rounding enters (scripts/float32_sensitivity.py, #4749)."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_SPEC = importlib.util.spec_from_file_location(
    "float32_sensitivity", _SCRIPTS / "float32_sensitivity.py"
)
fs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fs)


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(4)
        self.up = nn.Linear(4, 8)
        self.out = nn.Linear(8, 4)

    def forward(self, h):
        return h + self.out(F.gelu(self.up(self.norm(h))))


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(10, 4)
        self.layers = nn.ModuleList([_Layer(), _Layer()])

    def forward(self, ids):
        h = self.emb(ids) * 1000.0  # large values, so float32 rounding shows
        for layer in self.layers:
            h = layer(h)
        return h


ARCH = {
    "layers": "layers",
    "mlp_norm": "norm",
    "mlp_out": "out",
    "components": {
        "embedding": ["model.emb"],
        "MLP input": ["up"],
        "kept": ["model.layers.0", {"keep": ["up"]}],
    },
}


@pytest.fixture
def toy():
    torch.manual_seed(0)
    return _Toy().eval()


def test_top_share_is_the_norm_share_of_the_largest_dimensions():
    h = torch.tensor([[3.0, 0.0, 4.0, 0.0]])
    assert fs.top_share(h, 1).item() == pytest.approx(4 / 5)
    assert fs.top_share(h, 2).item() == pytest.approx(1.0)


def test_largest_move_is_the_largest_entry_difference():
    a = [torch.tensor([1.0, 2.0]), torch.tensor([0.0])]
    b = [torch.tensor([1.0, 2.5]), torch.tensor([-1.0])]
    assert fs.largest_move(a, b) == pytest.approx(1.0)
    assert fs.largest_move([], []) == 0.0


def test_massive_dims_sums_over_tokens_and_sorts():
    h = [torch.tensor([[0.0, 5.0, 1.0]]), torch.tensor([[0.0, -5.0, 2.0], [9.0, 0.0, 0.0]])]
    assert fs.massive_dims(h, 2) == [0, 1]
    assert fs.massive_dims([], 2) == []


def test_every_nth_spaces_evenly_and_keeps_all_for_none():
    assert fs.every_nth(list(range(10)), 5) == [0, 2, 4, 6, 8]
    assert fs.every_nth([1, 2], None) == [1, 2]
    assert fs.every_nth([1, 2], 9) == [1, 2]


def test_cast_reaches_nested_floating_tensors_only():
    ints = torch.tensor([1])
    out = fs._cast((torch.ones(1), [torch.ones(1)], {"a": torch.ones(1)}, ints, "x"), torch.float64)
    assert out[0].dtype == out[1][0].dtype == out[2]["a"].dtype == torch.float64
    assert out[3].dtype == torch.int64
    assert out[4] == "x"


def test_float64_runs_in_float64_and_returns_float32():
    lin = nn.Linear(2, 2)
    wrapped = fs.Float64(lin)
    assert wrapped.inner.weight.dtype == torch.float64
    assert lin.weight.dtype == torch.float32  # a copy: the original is not changed
    x = torch.randn(3, 2)
    out = wrapped(x)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, lin(x))


def test_float64_keeps_named_submodules_in_float32(toy):
    layer = toy.layers[0]
    wrapped = fs.Float64(layer, keep=["up"])
    assert isinstance(wrapped.inner.up, fs.Float32)
    assert wrapped.inner.up.inner.weight.dtype == torch.float32
    assert wrapped.inner.out.weight.dtype == torch.float64
    h = torch.randn(1, 3, 4)
    assert wrapped(h).dtype == torch.float32
    torch.testing.assert_close(wrapped(h), layer(h), rtol=1e-4, atol=1e-4)


def test_module_at_reads_lists_and_float64_copies(toy):
    assert fs.module_at(toy, "layers.1.up") is toy.layers[1].up
    toy.layers[0] = fs.Float64(toy.layers[0])
    assert fs.module_at(toy, "layers.0.up") is toy.layers[0].inner.up


def test_in_float64_swaps_and_restores(toy):
    original = toy.emb
    with fs.in_float64(toy, ["emb", "layers.0.up"], keep=[]):
        assert isinstance(toy.emb, fs.Float64)
        assert isinstance(toy.layers[0].up, fs.Float64)
    assert toy.emb is original
    assert isinstance(toy.layers[0].up, nn.Linear)


def test_component_paths_repeat_per_layer_and_carry_keep():
    assert fs.component_paths(ARCH, "embedding", 2) == (["emb"], [])
    assert fs.component_paths(ARCH, "MLP input", 2) == (["layers.0.up", "layers.1.up"], [])
    assert fs.component_paths(ARCH, "kept", 2) == (["layers.0"], ["up"])


def test_run_records_mlp_activations_and_layer_inputs(toy):
    ids = [torch.tensor([[1, 2, 3]])]
    acts, resid = fs.run(toy, ARCH, ids)
    assert acts[0][0].shape == (3, 8) and resid[1][0].shape == (3, 4)
    torch.testing.assert_close(resid[0][0], (toy.emb(ids[0]) * 1000.0)[0].double())
    assert not toy.layers[0].out._forward_pre_hooks  # the hooks are removed


def test_run_zeroes_the_named_dimensions_before_the_mlp_norm(toy):
    ids = [torch.tensor([[1, 2, 3]])]
    seen = []
    # A forward hook sees the input after every pre-hook, so after the zeroing.
    handle = toy.layers[1].norm.register_forward_hook(lambda _m, a, _o: seen.append(a[0].clone()))
    try:
        fs.run(toy, ARCH, ids, zero={1: [0, 2]})
    finally:
        handle.remove()
    assert seen[0][..., [0, 2]].abs().max() == 0
    assert seen[0][..., 1].abs().max() > 0


def test_moves_are_zero_against_itself_and_positive_against_float64(toy):
    import copy

    ids = [torch.tensor([[1, 2, 3]]), torch.tensor([[4, 5]])]
    m64 = copy.deepcopy(toy).double()
    same = fs.moves(m64, m64, ARCH, ids)
    assert same == {"mlp": [0.0, 0.0], "residual": [0.0, 0.0]}
    got = fs.moves(toy, m64, ARCH, ids)
    assert all(x > 0 for x in got["residual"][1:])
    with fs.in_float64(toy, ["layers.0", "layers.1", "emb"]):
        exact = fs.moves(toy, m64, ARCH, ids)
    assert max(exact["mlp"]) < max(got["mlp"])


def test_every_architecture_names_its_layers_and_mlp():
    for arch in fs.ARCHITECTURES.values():
        assert {"layers", "mlp_norm", "mlp_out", "components"} <= arch.keys()
    assert fs.ARCHITECTURES["EleutherAI/pythia-70m"]["parallel"] is True
    assert "parallel" not in fs.ARCHITECTURES["Qwen/Qwen2.5-0.5B"]


def test_residual_rows_give_scores_shares_and_sums(toy):
    import copy

    m64 = copy.deepcopy(toy).double()
    ids = [torch.tensor([[1, 2]]), torch.tensor([[3]])]
    rows, sums = fs.residual_rows(m64, ARCH, ids, 2)
    # The toy has no attention.
    assert rows[0] == {"kind": "scores", "max_abs_score": [0.0, 0.0], "mlp_sees": [0.0, 0.0]}
    assert [r["layer"] for r in rows[1:]] == [0, 1]
    assert 0 < rows[1]["top1_share_mean"] <= rows[1]["top2_share_mean"] <= 1
    assert sums[0][0].shape == (1, 4)
    assert len(fs.massive_dims(sums[0], 2)) == 2


class _Runner:
    """A stand-in for the runner ``measure`` loads: the toy model and a fixed encoding."""

    def __init__(self, model):
        self.model = model

    def encode(self, texts):
        return {"input_ids": torch.tensor([[len(t) % 10 for t in texts[0].split()]])}


@pytest.fixture
def toy_measure(monkeypatch, toy):
    import types

    import openinterpretability.cli as cli

    toy.config = types.SimpleNamespace(n_positions=2)
    monkeypatch.setitem(fs.ARCHITECTURES, "toy/model", ARCH)
    monkeypatch.setattr(cli, "_load_runner", lambda *a: _Runner(toy))
    return toy


def test_measure_emits_every_kind_and_cuts_texts_to_the_context(toy_measure):
    rows = []
    fs.measure("toy/model", ["a bb ccc dddd", "e ff"], rows.append)
    kinds = [r["kind"] for r in rows]
    assert kinds[:4] == ["scores", "residual", "residual", "move"]
    components = [r["component"] for r in rows if r["kind"] == "component"]
    assert components == ["embedding", "MLP input", "kept", "layer 0", "layer 1"]
    assert [r["k"] for r in rows if r["kind"] == "zeroed"] == [1, 2, 4]
    assert all(r["model"] == "toy/model" and r["texts"] == 2 for r in rows)
    # The toy model has 2 positions: a longer text is cut, so it still runs.
    assert len(rows[3]["mlp"]) == 2


def test_measure_without_sweep_leaves_out_the_components(toy_measure):
    rows = []
    fs.measure("toy/model", ["a bb"], rows.append, sweep=False)
    assert "component" not in {r["kind"] for r in rows}


def test_measure_without_zeroed_leaves_out_the_zeroed_rows(toy_measure):
    rows = []
    fs.measure("toy/model", ["a bb"], rows.append, zeroed=False)
    kinds = {r["kind"] for r in rows}
    assert "zeroed" not in kinds and "component" in kinds


def test_main_runs_controls_and_appends(toy_measure, monkeypatch, tmp_path):
    import json

    monkeypatch.setitem(fs.ARCHITECTURES, "toy/control", ARCH)
    monkeypatch.setattr(fs, "record_texts", lambda name: ["a bb", "ccc d", "e"])
    out = tmp_path / "rows.jsonl"
    out.write_text('{"kept": true}\n')
    argv = ["x", "--control", "toy/control", "--texts", "2", "--append", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    fs.main()
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows[0] == {"kept": True}
    assert {r["model"] for r in rows[1:]} == {"toy/control"}
    assert "component" not in {r["kind"] for r in rows[1:]}
    assert rows[1]["texts"] == 2
    assert "zeroed" in {r["kind"] for r in rows[1:]}
    monkeypatch.setattr(sys, "argv", [*argv, "--no-zeroed"])
    fs.main()
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows[-1]["kind"] == "move"  # the second run stops before the zeroed rows


def test_main_needs_a_model(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path / "o.jsonl")])
    with pytest.raises(SystemExit):
        fs.main()


def test_record_texts_reads_the_model_records_once_each(tmp_path, monkeypatch):
    class _Ex:
        def __init__(self, text):
            self.text = text

    class _Record:
        def __init__(self, texts):
            self.submission = type("S", (), {"top_examples": [_Ex(t) for t in texts]})

    folder = tmp_path / "experiments" / "a--b" / "L0" / "N1-positive"
    folder.mkdir(parents=True)
    (folder / "1.json").write_text("x,y")
    (folder / "2.json").write_text("y,z")
    monkeypatch.setattr(fs, "experiments_dir", lambda wiki: tmp_path / "experiments")
    monkeypatch.setattr(
        fs.AuditRecord, "model_validate_json", staticmethod(lambda s: _Record(s.split(",")))
    )
    assert fs.record_texts("a/b", tmp_path) == ["x", "y", "z"]
