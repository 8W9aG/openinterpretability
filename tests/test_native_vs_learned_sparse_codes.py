"""Tests for scripts/native_vs_learned_sparse_codes.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from click.testing import CliRunner

from openinterpretability.core.schemas import DictionaryProfile, FeatureIdentifier
from openinterpretability.harness.dictionaries import Dictionary

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
SCRIPT = SCRIPTS / "native_vs_learned_sparse_codes.py"
SPARSE_SCRIPT = SCRIPTS / "sparse_coding.py"


def _load_module(path: Path = SCRIPT, name: str = "native_vs_learned_sparse_codes"):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_sparse():
    return _load_module(SPARSE_SCRIPT, "sparse_coding")


def _toy_dictionary(skip: bool = False, scale: float = 1.0) -> Dictionary:
    w_dec = torch.eye(4) * scale
    w_skip = torch.eye(4) * 0.5 if skip else None
    return Dictionary(
        w_enc=torch.eye(4),
        b_enc=torch.zeros(4),
        w_dec=w_dec,
        b_dec=torch.tensor([0.1, 0.0, 0.0, 0.0]),
        threshold=None,
        activation="relu",
        subtract_decoder_bias=False,
        w_skip=w_skip,
    )


def test_sparse_target_subtracts_bias_and_skip():
    mod = _load_sparse()
    x = torch.tensor([[2.0, 4.0, 0.0, 0.0]])
    out = torch.tensor([[3.1, 5.0, 1.0, 0.0]])
    plain = mod.sparse_target(_toy_dictionary(skip=False), x, out)
    assert torch.allclose(plain, torch.tensor([[3.0, 5.0, 1.0, 0.0]]))
    skipped = mod.sparse_target(_toy_dictionary(skip=True), x, out)
    assert torch.allclose(skipped, torch.tensor([[2.0, 3.0, 1.0, 0.0]]))


def test_solver_fixed_and_backtracking_recover_exact_codes():
    mod = _load_sparse()
    # Fixed-step regime (L = 1 <= BACKTRACK_THRESHOLD)
    d_fixed = _toy_dictionary(skip=False, scale=1.0)
    solver = mod.SparseCodeSolver.for_dictionary(d_fixed, lam=0.2, steps=40)
    assert not solver.use_backtracking
    x = torch.zeros(2, 4)
    out = torch.tensor([[1.1, 0.0, 0.5, 0.0], [0.1, 2.0, 0.1, 0.0]])
    codes = solver.encode(x, out)
    # Exact non-negative LASSO solution for identity W_dec is relu(target - lam)
    expected = torch.tensor([[0.8, 0.0, 0.3, 0.0], [0.0, 1.8, 0.0, 0.0]])
    assert torch.allclose(codes, expected, atol=1e-4)

    # Backtracking regime (L = 25 > BACKTRACK_THRESHOLD)
    d_bt = _toy_dictionary(skip=False, scale=5.0)
    solver_bt = mod.SparseCodeSolver.for_dictionary(d_bt, lam=1.0, steps=60)
    assert solver_bt.use_backtracking
    codes_bt = solver_bt.encode(x, out)
    # For W_dec = 5 I, min 0.5||5 z - r||^2 + lam z => z = relu((5 r - lam) / 25)
    target = mod.sparse_target(d_bt, x, out)
    expected_bt = torch.relu((5.0 * target - 1.0) / 25.0)
    assert torch.allclose(codes_bt, expected_bt, atol=1e-3)


def test_solver_empty_input():
    mod = _load_sparse()
    solver = mod.SparseCodeSolver.for_dictionary(_toy_dictionary(), lam=0.1, steps=5)
    codes = solver.encode(torch.zeros(0, 4), torch.zeros(0, 4))
    assert codes.shape == (0, 4)


def test_explained_variance_zero_variance():
    mod = _load_sparse()
    d = _toy_dictionary()
    const = torch.ones(3, 4)
    assert mod.explained_variance(d, const, const, torch.zeros(3, 4)) == 0.0


def test_calibrate_lambda_matches_encoder_l0():
    mod = _load_sparse()
    d = _toy_dictionary(skip=True)
    x = torch.tensor([[2.0, 0.0, 1.0, 0.0], [0.0, 3.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    out = d.reconstruct(x)
    solver, stats = mod.calibrate_lambda(d, x, out, steps=30, iterations=10)
    assert abs(stats["sparse_l0"] - stats["encoder_l0"]) <= 0.5
    assert stats["sparse_ev"] > 0.8
    assert solver.lam >= 0.0


def test_sparse_code_unit_strengths_and_ablation(monkeypatch):
    mod = _load_sparse()
    d = _toy_dictionary(skip=False)
    solver = mod.SparseCodeSolver.for_dictionary(d, lam=0.0, steps=20)
    ident = FeatureIdentifier(model_name="m", layer=1, dictionary="d", feature_idx=2)
    profile = DictionaryProfile(
        kind="transcoder",
        repo="r",
        revision="rev",
        path="p",
        input_site="mlp_in",
        output_site="mlp_out",
        activation="relu",
        subtract_decoder_bias=False,
        n_features=4,
        density=0.1,
        tokens=10,
    )
    unit = mod.SparseCodeUnit(ident, profile, solver)
    x = torch.zeros(1, 2, 4)
    out = torch.tensor([[[0.1, 0.0, 2.5, 0.0], [0.1, 0.0, 0.0, 0.0]]])
    monkeypatch.setattr(mod, "dictionary_io", lambda *a: (x, out))
    s = unit.strengths(SimpleNamespace(), "hi")
    assert torch.allclose(s, torch.tensor([[2.5, 0.0]]), atol=1e-4)
    site, fn = unit.ablation(SimpleNamespace())["dictionary_interventions"][1]
    assert site == "mlp_in"
    ablated = fn(x, out)
    assert torch.allclose(ablated[0, 0, 2], torch.tensor(0.0), atol=1e-4)


def test_summarise_arm_and_live_latent_rows(tmp_path):
    mod = _load_module()
    rows_file = tmp_path / "baseline.jsonl"
    baseline = [
        {"arm": "latent", "outcome": "dead", "unit": "L0/F0"},
        {
            "arm": "latent",
            "outcome": "live",
            "unit": "L0/F1",
            "record": "r1.json",
            "verdict": "VERIFIED",
        },
        {
            "arm": "latent",
            "outcome": "live",
            "unit": "L0/F2",
            "record": "r2.json",
            "verdict": "VERIFIED",
        },
        {
            "arm": "positive_pole",
            "outcome": "live",
            "unit": "L0/N1+",
            "record": "p1.json",
            "verdict": "VERIFIED",
        },
        {
            "arm": "positive_pole",
            "outcome": "live",
            "unit": "L0/N2+",
            "record": "p2.json",
            "verdict": "REJECTED",
        },
    ]
    rows_file.write_text("\n".join(json.dumps(r) for r in baseline) + "\n", encoding="utf-8")
    assert len(mod.live_latent_rows(rows_file)) == 2
    arm = mod.ArmConfig("toy", "Toy", rows_file, 128, 64, 20)
    unit_rows = [
        {
            "unit": "L0/F1",
            "verdict_stored": "VERIFIED",
            "verdict_encoder": "VERIFIED",
            "verdict_sparse": "VERIFIED",
        },
        {
            "unit": "L0/F2",
            "verdict_stored": "VERIFIED",
            "verdict_encoder": "VERIFIED",
            "verdict_sparse": "REJECTED",
        },
    ]
    summary = mod.summarise_arm(arm, unit_rows)
    assert summary["dead_draws"] == 1
    assert summary["sparse_verified"] == 1
    assert summary["flipped_vs_encoder"] == ["L0/F2"]
    assert 0.0 <= summary["fisher_p_live_sparse"] <= 1.0


def test_patch_submission_unit_restores_original():
    import openinterpretability.agents.review_measurements as rm

    mod = _load_sparse()
    original = rm.submission_unit
    solver = mod.SparseCodeSolver.for_dictionary(_toy_dictionary(), lam=0.1, steps=5)
    with mod.patch_submission_unit(solver):
        assert rm.submission_unit is not original
        sub = SimpleNamespace(
            identifier=FeatureIdentifier(model_name="m", layer=0, dictionary="d", feature_idx=0),
            dictionary_profile=SimpleNamespace(),
            first_token_floor=True,
        )
        unit = rm.submission_unit(sub)
        assert isinstance(unit, mod.SparseCodeUnit)
        assert unit.skip_first is True
    assert rm.submission_unit is original


def test_cli_skips_completed_and_prints_summary(tmp_path, monkeypatch):
    mod = _load_module()
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"text": "hello world"}\n', encoding="utf-8")
    rows_file = tmp_path / "rows.jsonl"
    rows_file.write_text(
        json.dumps(
            {
                "arm": "latent",
                "outcome": "live",
                "unit": "L0/F1",
                "record": "r1.json",
                "verdict": "VERIFIED",
            }
        )
        + "\n"
        + json.dumps(
            {
                "arm": "positive_pole",
                "outcome": "live",
                "unit": "L0/N1+",
                "record": "p1.json",
                "verdict": "REJECTED",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "out.jsonl"
    out.write_text(
        json.dumps(
            {
                "kind": "unit",
                "arm_key": "gpt2",
                "unit": "L0/F1",
                "record": "r1.json",
                "verdict_stored": "VERIFIED",
                "verdict_encoder": "VERIFIED",
                "verdict_sparse": "VERIFIED",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setitem(
        mod.ARMS, "gpt2", mod.ArmConfig("gpt2", "GPT-2 small", rows_file, 128, 64, 10)
    )
    monkeypatch.setattr(mod, "run_arm", lambda *a: None)
    res = CliRunner().invoke(
        mod.main, ["--arm", "gpt2", "--corpus", str(corpus), "--out", str(out)]
    )
    assert res.exit_code == 0, res.output
    summary = json.loads(res.output.strip())
    assert summary["sparse_verified"] == 1
    assert summary["poles_verified"] == 0


def test_multi_layer_io_and_skip_causal_readouts():
    import openinterpretability.agents.reviewer as reviewer

    sp = _load_sparse()
    orig = reviewer.causal_readouts
    with sp.skip_causal_readouts():
        assert reviewer.causal_readouts("a", b=1) == (None, None)
    assert reviewer.causal_readouts is orig

    def run(_inp, dictionary_interventions):
        for layer in sorted(dictionary_interventions):
            _, fn = dictionary_interventions[layer]
            fn(torch.ones(1, 2, 4) * (layer + 1), torch.ones(1, 2, 4) * (layer + 2))

    io = sp.multi_layer_io(
        SimpleNamespace(run_with_interventions=run), None, {0: "mlp_in", 2: "mlp_in"}
    )
    assert set(io) == {0, 2}
    assert torch.allclose(io[2][0], torch.ones(1, 2, 4) * 3)


def test_collect_calibration_and_scan_layers_max(monkeypatch):
    mod = _load_module()
    sp = _load_sparse()
    d = _toy_dictionary(skip=False)
    solver = sp.SparseCodeSolver.for_dictionary(d, lam=0.0, steps=15)
    batch = SimpleNamespace(
        encoded=None,
        counted=torch.tensor([[True, True, False]]),
        first=torch.tensor([[True, False, False]]),
    )
    monkeypatch.setattr(mod, "batches", lambda *_a, **_kw: [batch])
    x = torch.zeros(1, 3, 4)
    out = torch.tensor([[[0.1, 5.0, 0.0, 0.0], [0.1, 2.0, 0.0, 0.0], [0.1, 9.0, 0.0, 0.0]]])
    monkeypatch.setattr(mod, "multi_layer_io", lambda *_a: {0: (x, out)})

    cal = mod.collect_calibration_many(SimpleNamespace(), [], {0: "mlp_in"}, n_tokens=1)
    assert cal[0][0].shape == (1, 4)
    max_all, max_nf, density = mod.scan_layers_max(
        SimpleNamespace(), [], {0: "mlp_in"}, {0: solver}, {0: [1, 2]}
    )
    assert abs(max_all[0][1] - 5.0) < 1e-3
    assert abs(max_nf[0][1] - 2.0) < 1e-3
    assert density[0][1] == 1.0
    assert density[0][2] == 0.0


def test_evaluate_unit_and_run_arm(tmp_path, monkeypatch):
    mod = _load_module()
    sp = _load_sparse()
    d = _toy_dictionary(skip=False)
    solver = sp.SparseCodeSolver.for_dictionary(d, lam=0.0, steps=10)

    class _FakeSub:
        identifier = FeatureIdentifier(model_name="m", layer=0, dictionary="d", feature_idx=1)
        dictionary_profile = DictionaryProfile(
            kind="transcoder",
            repo="r",
            revision="rev",
            path="p",
            input_site="mlp_in",
            output_site="mlp_out",
            activation="relu",
            subtract_decoder_bias=False,
            n_features=4,
            density=0.1,
            tokens=10,
        )
        max_activation = 2.0

        def model_copy(self, update=None):
            return SimpleNamespace(
                identifier=self.identifier,
                dictionary_profile=self.dictionary_profile,
                max_activation=update["max_activation"],
                first_token_floor=update["first_token_floor"],
            )

    fake_verdict = SimpleNamespace(
        status="VERIFIED",
        reviewer_agent_model="rev",
        policy=SimpleNamespace(protocol_version="0.12"),
        metrics=SimpleNamespace(balanced_accuracy=0.95, gates={"specificity": True}),
    )
    fake_rec = SimpleNamespace(submission=_FakeSub(), verdict=fake_verdict)
    rec_path = tmp_path / "rec.json"
    rec_path.write_text("{}", encoding="utf-8")
    rows_path = tmp_path / "rows.jsonl"
    row = {"arm": "latent", "outcome": "live", "unit": "L0/F1", "record": str(rec_path)}
    rows_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    out_path = tmp_path / "out.jsonl"

    monkeypatch.setattr(mod.AuditRecord, "model_validate_json", lambda *_a: fake_rec)
    import openinterpretability.agents.reviewer as reviewer

    monkeypatch.setattr(reviewer, "probes_from_verdict", lambda _v: [])
    monkeypatch.setattr(reviewer, "evaluate_submission", lambda *_a, **_kw: fake_verdict)
    monkeypatch.setattr(mod, "has_first_token_floor", lambda *_a: False)
    monkeypatch.setattr(mod, "load_dictionary", lambda *_a: d)
    monkeypatch.setattr(mod, "scan_pieces", lambda *_a: [])
    monkeypatch.setattr(
        mod, "collect_calibration_many", lambda *_a: {0: (torch.ones(2, 4), torch.ones(2, 4))}
    )
    monkeypatch.setattr(
        mod,
        "calibrate_lambda",
        lambda *_a, **_kw: (
            solver,
            {"lam": 0.0, "sparse_l0": 1.0, "encoder_l0": 1.0, "sparse_ev": 1.0, "encoder_ev": 1.0},
        ),
    )
    monkeypatch.setattr(
        mod, "scan_layers_max", lambda *_a: ({0: {1: 2.5}}, {0: {1: 2.0}}, {0: {1: 0.5}})
    )
    import openinterpretability.cli as cli_mod

    monkeypatch.setattr(
        cli_mod, "_load_unit_runner", lambda *_a: SimpleNamespace(device=torch.device("cpu"))
    )
    arm = mod.ArmConfig("toy", "Toy", rows_path, 128, 64, 10)
    mod.run_arm(arm, tmp_path / "corpus.jsonl", out_path, "cpu", "float32")
    written = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert [r["kind"] for r in written] == ["layer", "unit"]
    assert written[1]["verdict_sparse"] == "VERIFIED"
    # Second call skips already completed units
    mod.run_arm(arm, tmp_path / "corpus.jsonl", out_path, "cpu", "float32")
    assert len(out_path.read_text(encoding="utf-8").splitlines()) == 2
