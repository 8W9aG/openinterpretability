"""``scripts/toy_superposition.py``: the toy-model check of the finders (issue #5136)."""

import importlib.util
import json
import sys
from pathlib import Path

import torch
from click.testing import CliRunner

_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))  # the script imports toy_superposition_stats beside it
_SPEC = importlib.util.spec_from_file_location(
    "toy_superposition", _SCRIPTS / "toy_superposition.py"
)
toy = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(toy)


def _identity_model(n: int) -> "toy.AbsModel":
    """A model with 2n neurons that computes |x| exactly: ReLU(x) + ReLU(-x)."""
    model = toy.AbsModel(n, 2 * n)
    with torch.no_grad():
        eye = torch.eye(n)
        model.w1.copy_(torch.cat([eye, -eye]))
        model.w2.copy_(torch.cat([eye, eye], dim=1))
        model.b.zero_()
    return model


def test_features_follow_the_sparsity():
    g = torch.Generator().manual_seed(0)
    assert float(toy.features(50, 4, 0.0, g).ne(0).float().mean()) == 1.0
    x = toy.features(2000, 4, 0.75, g)
    assert 0.2 < float(x.ne(0).float().mean()) < 0.3
    assert float(x.abs().max()) <= 1.0


def test_error_ratio_tells_a_used_feature_from_one_the_model_ignores():
    model = _identity_model(3)
    g = torch.Generator().manual_seed(0)
    assert toy.error_ratio(model, 1, g) < 1e-6
    with torch.no_grad():
        model.w1[:, 1] = 0.0  # feature 1 no longer reaches any neuron
    assert abs(toy.error_ratio(model, 1, g) - 1.0) < 1e-6


def test_attributions_and_circuit_rows_rank_the_features_own_neurons_first():
    model = _identity_model(3)
    x = torch.zeros(4, 3)
    x[:, 0] = torch.tensor([0.5, -0.5, 1.0, -1.0])
    values = toy.attributions(model, x, 0)
    assert values.tolist() == [0.375, 0.0, 0.0, 0.375, 0.0, 0.0]
    rows = toy.circuit_rows(values)
    assert {r["neuron_idx"] for r in rows[:2]} == {0, 3}
    assert [r["rank"] for r in rows] == list(range(1, 7))


def test_run_feature_recovers_a_monosemantic_feature_and_marks_the_baselines():
    model = _identity_model(2)  # 4 neurons, so only k = 2 runs
    rows = toy.run_feature(model, 1, 0.5, torch.Generator().manual_seed(0), 200)
    by = {(r["finder"], r["k"]): r for r in rows}
    assert {f for f, _ in by} == {"sparse-probe", "circuit", "ceiling", "random"}
    for finder in ("sparse-probe", "circuit", "ceiling"):
        assert by[(finder, 2)]["recovered"] is True
        assert sorted(by[(finder, 2)]["neurons"]) == [1, 3]
        assert by[(finder, 2)]["support_overlap"] == 1.0
    assert by[("random", 2)]["recovered"] is None
    assert by[("random", 2)]["cosine"] < 0.9
    assert by[("sparse-probe", 2)]["probe_accuracy"] >= 0.8  # a value near 0 looks off


def test_run_feature_counts_a_circuit_with_too_few_members_as_not_recovered():
    model = _identity_model(2)
    with torch.no_grad():
        model.w1[2:] = 0.0  # only the positive-side neuron reads feature 0
    rows = toy.run_feature(model, 0, 0.5, torch.Generator().manual_seed(0), 200)
    circuit = next(r for r in rows if r["finder"] == "circuit" and r["k"] == 2)
    assert circuit["neurons"] == [] and circuit["recovered"] is False


def test_summary_counts_each_sparsitys_represented_features_once():
    feature = {"kind": "feature", "sparsity": 0.0, "seed": 0}
    rows = [
        {**feature, "feature": 0, "represented": True},
        {**feature, "feature": 1, "represented": True},
        {**feature, "feature": 2, "represented": False},
        {"kind": "finder", "sparsity": 0.0, "seed": 0, "feature": 0, "finder": "circuit",
         "k": 2, "cosine": 0.95, "recovered": True},
        {"kind": "finder", "sparsity": 0.0, "seed": 0, "feature": 1, "finder": "circuit",
         "k": 2, "cosine": 0.5, "recovered": False},
    ]  # fmt: skip
    (row,) = toy.summary(rows)
    assert (row["represented"], row["recovered"], row["rate"]) == (2, 1, 0.5)
    assert row["median_cosine"] == 0.95


def test_main_writes_feature_finder_and_summary_rows(tmp_path):
    out = tmp_path / "r.jsonl"
    args = ["--out", str(out), "--sparsities", "0.5", "--seeds", "0", "--n", "4", "--m", "8",
            "--steps", "300", "--rows", "200"]  # fmt: skip
    result = CliRunner().invoke(toy.main, args)
    assert result.exit_code == 0, result.output
    assert "1/1 S=0.5 seed=0 done" in result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    kinds = {r["kind"] for r in rows}
    assert {"feature", "summary"} <= kinds
    features = [r for r in rows if r["kind"] == "feature"]
    assert [r["feature"] for r in features] == [0, 1, 2, 3]
    assert all(len(r["truth"]) == 8 for r in features)
    represented = sum(r["represented"] for r in features)
    finders = [r for r in rows if r["kind"] == "finder"]
    assert len(finders) == represented * sum(k < 8 for k in toy.KS) * 4


def test_main_resumes_from_the_partial_file_and_removes_it(tmp_path, monkeypatch):
    out = tmp_path / "r.jsonl"
    partial = tmp_path / "r.jsonl.partial"
    kept = {"kind": "feature", "sparsity": 0.5, "seed": 0, "feature": 0, "represented": False}
    other = {**kept, "seed": 9}  # a model that this run does not ask for
    partial.write_text(json.dumps(kept) + "\n" + json.dumps(other) + "\n")
    trained = []

    def fake_run_model(sparsity, seed, **_):
        trained.append((sparsity, seed))
        return [{**kept, "seed": seed}]

    monkeypatch.setattr(toy, "run_model", fake_run_model)
    args = ["--out", str(out), "--sparsities", "0.5", "--seeds", "0,1"]
    result = CliRunner().invoke(toy.main, args)
    assert result.exit_code == 0, result.output
    assert trained == [(0.5, 1)]
    assert not partial.exists()
    seeds = [json.loads(line)["seed"] for line in out.read_text().splitlines()]
    assert seeds == [0, 1]


def test_summarise_rewrites_the_summary_rows_and_trains_nothing(tmp_path, monkeypatch):
    feature = {"kind": "feature", "sparsity": 0.0, "seed": 0, "feature": 0, "represented": True,
               "truth": [1.0, 0.0, 0.0]}  # fmt: skip
    finder = {"kind": "finder", "sparsity": 0.0, "seed": 0, "feature": 0, "k": 2,
              "cosine": 0.95, "recovered": True, "neurons": [0, 1]}  # fmt: skip
    rows = [feature, {**finder, "finder": "circuit", "direction": [1.0, 0.1, 0.0]},
            {**finder, "finder": "sparse-probe", "direction": [1.0, 0.0, 0.0],
             "probe_accuracy": 0.9}, {"kind": "summary", "stale": True}]  # fmt: skip
    out = tmp_path / "r.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(toy, "run_model", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    result = CliRunner().invoke(toy.main, ["--out", str(out), "--summarise"])
    assert result.exit_code == 0, result.output
    written = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["kind"] for r in written] == ["feature", "finder", "finder", "summary", "summary",
                                            "agreement"]  # fmt: skip
    assert not any(r.get("stale") for r in written)
    assert written[-1]["shared"] == 1.0
