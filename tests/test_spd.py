"""A Stochastic Parameter Decomposition of the down projection, read as a dictionary.

scripts/train_spd.py writes each subcomponent as two latents. Read back through the
harness, they must give exactly SPD's projection with every subcomponent masked by its
causal importance.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from openinterpretability.agents.proposer import format_dictionary_profile
from openinterpretability.core.schemas import DictionaryProfile
from openinterpretability.harness.dictionaries import load_dictionary
from openinterpretability.harness.hooks import NeuronHookRunner
from tests.conftest import VOCAB, FakeTokenizer

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))  # train_spd imports train_transcoders
_SPEC = importlib.util.spec_from_file_location("train_spd", SCRIPTS / "train_spd.py")
train_spd = sys.modules["train_spd"] = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(train_spd)
spd_model = sys.modules["spd_model"]

LAYER, COMPONENTS = 1, 24
DOWN, UP = (LAYER, "down"), (LAYER, "up")


def _settings(out: Path, gate: str, **changes):
    options = dict(
        model_name="tiny-gpt2", revision=None, layers="all", matrices="down", components=COMPONENTS,
        d_gate=4, gate=gate, init="random", steps=1, batch_rows=4, seq_len=16, lr=1e-3,
        faith_warmup_steps=0,
        coeff_faith=1.0, coeff_stoch=1.0, coeff_layerwise=1.0, coeff_ci_masked=1.0,
        coeff_ci_output=1.0, coeff_imp=1e-3, center=True, p_start=2.0, p_end=1.0,
        p_anneal=1.0, imp_beta=0.5, imp_eps=1e-3, leaky_alpha=0.01, grad_clip=1.0,
        gate_grad_clip=1.0, eval_every=1, alive_rows=4, seed=0, device="cpu",
        scan_corpus=out, out=out, resume=None,
    )  # fmt: skip
    return train_spd.Settings(**options | changes)


@pytest.fixture(params=["component", "layer"])
def exported(tiny_gpt2, tmp_path, request):
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    cfg = _settings(tmp_path, request.param)
    ids = torch.randint(0, VOCAB, (4, 16), generator=torch.Generator().manual_seed(1))
    dec = train_spd.Decomposer(runner, [0, LAYER], cfg)
    try:
        dec.set_means(ids)
        _, hidden, inner, logits = dec.importance(ids)
        stats = {"final": train_spd.evaluate(dec, ids)}
        train_spd.export(dec, cfg, ids, stats)
    finally:
        dec.close()
    part = dec.parts[DOWN]
    profile = DictionaryProfile(
        kind="spd", repo=str(tmp_path), path=f"layer_{LAYER}.safetensors",
        input_site="mlp_hidden", activation="causal_importance",
        n_features=2 * COMPONENTS, density=0.5, tokens=1,
    )  # fmt: skip
    assert part.mean.abs().sum() > 0
    h = hidden[DOWN][:, 1:] + part.mean  # importance() returns them centred
    expected = (inner[DOWN][:, 1:] * logits[DOWN][:, 1:].clamp(0, 1)) @ part.u + part.offset()
    return load_dictionary(profile), profile, h, expected.detach()


def test_latent_pairs_reconstruct_the_ci_masked_projection(exported):
    dictionary, _, h, expected = exported
    assert dictionary.n_features % 2 == 0
    torch.testing.assert_close(dictionary.reconstruct(h), expected, atol=1e-5, rtol=1e-4)


def test_each_pair_has_one_sign_active_per_token(exported):
    dictionary, _, h, _ = exported
    acts = dictionary.encode(h).unflatten(-1, (-1, 2))
    assert not ((acts[..., 0] > 0) & (acts[..., 1] > 0)).any()
    assert (acts > 0).any()


def test_a_latent_alone_reads_as_in_the_whole_dictionary(exported):
    dictionary, _, h, _ = exported
    acts = dictionary.encode(h)
    torch.testing.assert_close(dictionary.feature(h, 3), acts[..., 3])
    picked = torch.tensor([0, 5, 6])
    torch.testing.assert_close(dictionary.feature(h, picked), acts[..., picked])


def test_the_proposer_reads_an_spd_latent_as_a_piece_of_the_weights(exported):
    _, profile, _, _ = exported
    text = format_dictionary_profile(profile)
    assert "parameter decomposition" in text
    assert "causal importance" in text


def test_resume_loads_the_checkpoint_and_continues(tiny_gpt2, tmp_path):
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    rows = torch.randint(0, VOCAB, (8, 16), generator=torch.Generator().manual_seed(2)).tolist()
    valid = torch.tensor(rows[:4])
    first = train_spd.Decomposer(runner, [LAYER], _settings(tmp_path, "layer"))
    try:
        first.set_means(valid)
        train_spd.train(first, first.cfg, rows, valid)
    finally:
        first.close()
    checkpoint = tmp_path / "checkpoint.pt"
    cfg = _settings(tmp_path, "layer", steps=2, resume=checkpoint, seed=5)
    resumed = train_spd.Decomposer(runner, [LAYER], cfg)
    try:
        assert train_spd.first_step(resumed, cfg) == 1
        for name, value in first.parts[DOWN].state_dict().items():
            torch.testing.assert_close(resumed.parts[DOWN].state_dict()[name], value)
        train_spd.train(resumed, cfg, rows, valid)
    finally:
        resumed.close()
    assert torch.load(checkpoint)["step"] == 1


@pytest.mark.parametrize("site", [DOWN, UP])
def test_neuron_init_makes_each_subcomponent_one_neuron(tiny_gpt2, tmp_path, site):
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    d_mlp = spd_model.linear_weight(runner.down_proj(LAYER))[0].shape[0]
    cfg = _settings(tmp_path, "layer", init="neurons", components=d_mlp, matrices="both")
    dec = train_spd.Decomposer(runner, [LAYER], cfg)
    dec.close()
    part = dec.parts[site]
    neurons = part.v if site == DOWN else part.u  # the side the neurons are on
    torch.testing.assert_close(neurons, torch.eye(d_mlp))
    torch.testing.assert_close(part.delta(), torch.zeros_like(part.w_target))


@pytest.mark.parametrize("site", [DOWN, UP])
def test_split_init_makes_noisy_copies_that_sum_to_the_weights(tiny_gpt2, tmp_path, site):
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    d_mlp = spd_model.linear_weight(runner.down_proj(LAYER))[0].shape[0]
    k = 3
    cfg = _settings(tmp_path, "layer", init="split", components=k * d_mlp, matrices="both")
    dec = train_spd.Decomposer(runner, [LAYER], cfg)
    dec.close()
    part = dec.parts[site]
    neuron_side = part.v.T if site == DOWN else part.u  # [C, d_mlp]
    weight_side = part.u if site == DOWN else part.v.T  # [C, other]
    # Subcomponent i * k + j is copy j of neuron i: it reads (or writes) neuron i only.
    torch.testing.assert_close(neuron_side, torch.eye(d_mlp).repeat_interleave(k, dim=0))
    torch.testing.assert_close(part.delta(), torch.zeros_like(part.w_target))  # exact sum
    weights = part.w_target if site == DOWN else part.w_target.T  # row i is neuron i
    copies = weight_side.view(d_mlp, k, -1)
    torch.testing.assert_close(copies.sum(dim=1), weights)
    share = weights / k
    noise = (copies - share[:, None]).norm(dim=2)  # [d_mlp, k]
    expected = spd_model.SPLIT_NOISE * share.norm(dim=1)  # the noise's norm, about
    assert (noise > 0).all()  # each copy differs from an even share
    ratio = (noise.mean(dim=1) / expected).median()
    assert 0.5 < ratio < 1.5


@pytest.mark.parametrize("count", [4, 7, 13])  # one copy, and not a multiple of d_mlp = 4
def test_split_init_refuses_a_count_that_is_not_two_or_more_copies(count):
    w = torch.randn(4, 3)  # [d_mlp, d_model]: the down projection reads the neurons
    with pytest.raises(ValueError, match="init='split' needs C = k \\* d_mlp"):
        spd_model.split_neurons(w, count, "in", torch.Generator().manual_seed(0))


def test_split_init_finds_the_neurons_on_the_output_side_of_the_input_projection():
    w = torch.randn(3, 4)  # [d_model, d_mlp]: the input projection writes the neurons
    v, u = spd_model.split_neurons(w, 8, "out", torch.Generator().manual_seed(0))
    assert v.shape == (3, 8) and u.shape == (8, 4)
    torch.testing.assert_close(v @ u, w)


def test_both_matrices_train_and_report_the_input_projection(tiny_gpt2, tmp_path):
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    rows = torch.randint(0, VOCAB, (8, 16), generator=torch.Generator().manual_seed(3)).tolist()
    valid = torch.tensor(rows[:4])
    cfg = _settings(tmp_path, "layer", matrices="both")
    dec = train_spd.Decomposer(runner, [LAYER], cfg)
    try:
        assert set(dec.parts) == {DOWN, UP} and set(dec.acts) == {UP}
        dec.set_means(valid)
        train_spd.train(dec, cfg, rows, valid)
        report = train_spd.evaluate(dec, valid)
    finally:
        dec.close()
    assert set(report["l0"]) == {str(LAYER), f"{LAYER}.up"}
    saved = spd_model.load_parts(torch.load(tmp_path / "checkpoint.pt")["parts"])
    assert set(saved) == {DOWN, UP}


def test_the_input_projection_with_every_mask_on_is_the_model(tiny_gpt2, tmp_path):
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    dec = train_spd.Decomposer(runner, [LAYER], _settings(tmp_path, "layer", matrices="up"))
    ids = torch.randint(0, VOCAB, (2, 16), generator=torch.Generator().manual_seed(4))
    try:
        dec.set_means(ids)
        target = dec.logits(ids)
        ones = (torch.ones(2, 16, COMPONENTS), torch.ones(2, 16))  # subcomponents + delta = W
        torch.testing.assert_close(dec.logits(ids, {UP: ones}), target, atol=1e-4, rtol=1e-4)
    finally:
        dec.close()


def test_old_checkpoints_key_down_projections_by_layer():
    assert spd_model.load_parts({3: "a", (4, "up"): "b"}) == {(3, "down"): "a", (4, "up"): "b"}


def test_input_neuron_curve_picks_the_neurons_that_moved_most():
    compare = pytest.importorskip("spd_compare")
    w, offset = torch.eye(3), torch.zeros(3)
    x = torch.tensor([[5.0, 1.0, -9.0], [-9.0, 0.0, 2.0], [0.5, 4.0, -9.0], [1.0, -9.0, 3.0]])
    act = torch.nn.functional.relu
    curve = compare.up_neuron_curve(w, offset, x, act, [1, 2, 3])
    y = act(x)
    best_one = torch.zeros_like(y).scatter_(1, y.argmax(1, keepdim=True), y.max(1, True).values)
    assert curve[1] == pytest.approx(compare.explained(y, best_one))
    assert curve[1] < curve[2] <= curve[3] == pytest.approx(1.0)


def test_a_dropped_input_neuron_rests_at_its_ablated_value():
    compare = pytest.importorskip("spd_compare")
    w, offset, x = torch.eye(2), torch.tensor([1.0, 2.0]), torch.tensor([[3.0, 0.0], [0.0, 1.0]])
    curve = compare.up_neuron_curve(w, offset, x, torch.nn.functional.relu, [1, 2])
    assert curve[1] == pytest.approx(1.0)  # each token moves one neuron from its offset
    assert curve[2] == pytest.approx(1.0)


def _results():
    return pytest.importorskip("spd_input_results")


def test_results_read_a_log_with_drive_escapes(tmp_path):
    log = tmp_path / "C.log"
    log.write_text(
        'Fetching 0%| \\[00:00\\]\nstep 7: {"step": 7, "explained\\_variance": {"0.up": 0.5}} '
        "(1.0 h left)  \nL0.up: 12 of 24 subcomponents alive  \n"
    )
    rows, alive = _results().read_log(log)
    assert rows == [{"step": 7, "explained_variance": {"0.up": 0.5}}]
    assert alive == {"0.up": 12}


@pytest.mark.parametrize(
    ("fit", "expected"), [(0.1, 16), (0.5, 16), (0.75, 32), (1.0, 64), (2, 64)]
)
def test_neurons_for_fit_interpolates_and_stays_on_the_curve(fit, expected):
    curve = {"16": 0.5, "64": 1.0}
    assert _results().neurons_for_fit(curve, fit) == pytest.approx(expected)


def test_summary_reads_only_the_settled_evaluations():
    results = _results()
    settled = {name: 0.0 for name in results.WEIGHTS} | {"imp": 1000.0, "kl_ci": 0.2,
                                                        "ce_unrecovered": 0.1}  # fmt: skip
    early = {**settled, "step": 0, "imp": 9e9, "kl_ci": 9.0, "ce_unrecovered": 9.0}
    rows = [early, {**settled, "step": results.SETTLED_FROM},
            {**settled, "step": 49_999, "imp": 3000.0, "l0": {"0": 1.5, "0.up": 2.0}}]  # fmt: skip
    summary = results.summary_row("C", rows)
    assert summary["evaluations"] == 2
    assert summary["objective"] == pytest.approx(0.12)
    assert summary["kl"] == 0.2
    assert summary["active_total"] == 3.5


def test_a_resumed_run_settles_from_its_own_step():
    results = _results()
    row = {name: 0.0 for name in results.WEIGHTS} | {"kl_ci": 0.2, "ce_unrecovered": 0.1}
    rows = [{**row, "step": 50_000, "imp": 9e9}, {**row, "step": 51_000},
            {**row, "step": 52_000, "l0": {"0": 1.0}}]  # fmt: skip
    assert results.summary_row("C", rows)["evaluations"] == 3
    summary = results.summary_row("E", rows)  # E's first evaluation follows a new optimizer
    assert summary["evaluations"] == 2
    assert summary["importance_term"] == 0.0
    long_rows = [{**row, "step": 189_000, "imp": 9e9}, {**row, "step": 190_000},
                 {**row, "step": 199_999, "l0": {"0": 1.0}}]  # fmt: skip
    summary_e2 = results.summary_row("E2", long_rows)
    assert summary_e2["evaluations"] == 2
    assert summary_e2["importance_term"] == 0.0


def test_trace_row_records_weighted_objective():
    results = _results()
    row = {name: 0.0 for name in results.WEIGHTS} | {
        "step": 199_999,
        "kl_ci": 0.095,
        "ce_unrecovered": 0.015,
        "imp": 10_000.0,
        "ci_output": 0.25,
    }
    trace = results.trace_row("E2", row)
    assert trace["objective"] == pytest.approx(3.1)
    assert trace["kl"] == 0.095


@pytest.mark.parametrize(("k", "expected"), [(16, 0.2), (32, 0.5), (64, 0.8), (128, 0.9)])
def test_fit_at_interpolates_on_a_log_scale(k, expected):
    curve = {"16": 0.2, "64": 0.8, "128": 0.9}
    assert _results().fit_at(curve, k) == pytest.approx(expected)


@pytest.mark.parametrize("k", [8, 256])
def test_fit_at_refuses_a_count_off_the_curve(k):
    with pytest.raises(ValueError, match="outside"):
        _results().fit_at({"16": 0.2, "128": 0.9}, k)


def test_count_rows_cut_both_runs_to_the_lower_count():
    curve = {"16": 0.1, "64": 0.4, "256": 0.7}
    layers = {
        "C": {"0.up": {"spd_l0": 64.0, "spd_curve": curve},
              "0": {"spd_l0": 16.0, "spd_curve": curve, "neuron_curve": {"16": 0.3, "256": 0.6}}},
        "D": {"0.up": {"spd_l0": 256.0, "spd_curve": {"16": 0.2, "64": 0.6, "256": 0.9}},
              "0": {"spd_l0": 64.0, "spd_curve": curve}},
        "E": {"0.up": {"spd_l0": 1.0, "spd_curve": curve},
              "0": {"spd_l0": 1.0, "spd_curve": curve}},
    }  # fmt: skip
    rows = _results().count_rows(layers, {"0.up": {"16": 0.5, "256": 0.8}})
    up, down = rows
    assert up == {"kind": "count", "site": "0.up", "layer": 0, "matrix": "up", "k": 64.0,
                  "fit": {"C": 0.4, "D": 0.6, "E": 0.4}, "neurons": 0.65}  # fmt: skip
    assert down["k"] == 16.0  # run C's lower count; run E's own count plays no part
    assert down["matrix"] == "down"
    assert down["neurons"] == 0.3  # the down baseline is the site's own neuron curve


def test_count_rows_take_the_pair_that_sets_the_count():
    curve = {"16": 0.1, "64": 0.4, "256": 0.7}
    layers = {"C1": {"0.up": {"spd_l0": 256.0, "spd_curve": curve}},
              "D1": {"0.up": {"spd_l0": 64.0, "spd_curve": curve}}}  # fmt: skip
    (row,) = _results().count_rows(layers, {"0.up": curve}, ("C1", "D1"))
    assert row["k"] == 64.0
    assert row["fit"] == {"C1": 0.4, "D1": 0.4}


def test_seed_count_rows_cut_each_seed_to_its_own_lower_count():
    results = _results()
    curve = {"16": 0.1, "64": 0.4, "256": 0.7}
    counts = {"C": 16.0, "D": 64.0, "C1": 64.0, "D1": 256.0, "C2": 256.0, "D2": 64.0}
    layers = {run: {"0.up": {"spd_l0": k, "spd_curve": curve}} for run, k in counts.items()}
    rows = results.seed_count_rows(layers, {"0.up": curve})
    assert [(row["seed"], row["k"]) for row in rows] == [(0, 16.0), (1, 64.0), (2, 64.0)]
    assert {row["kind"] for row in rows} == {"seed_count"}
    assert rows[1]["fit"] == {"C": 0.4, "D": 0.4}  # keyed by start, not by the seed's run


def test_seed_rows_give_each_starts_spread_and_a_welch_interval_on_the_gap():
    results = _results()
    kl = {"C": 0.16, "C1": 0.13, "C2": 0.15, "D": 0.09, "D1": 0.08, "D2": 0.10}
    values = {run: {metric: v for metric in results.SEED_METRICS} for run, v in kl.items()}
    rows = {row["metric"]: row for row in results.seed_rows(values)}
    assert list(rows) == list(results.SEED_METRICS)
    row = rows["kl"]
    assert row["kind"] == "seeds"
    assert row["C"]["values"] == [0.16, 0.13, 0.15]
    assert row["C"]["mean"] == pytest.approx(0.1466667, abs=1e-6)
    assert row["C"]["sd"] == pytest.approx(0.0152753, abs=1e-6)
    assert (row["C"]["min"], row["C"]["max"]) == (0.13, 0.16)
    assert row["gap"] == pytest.approx(-0.0566667, abs=1e-6)
    assert row["gap_per_seed"] == pytest.approx([-0.07, -0.05, -0.05])
    # Welch: se = sqrt((0.0152753² + 0.01²) / 3) = 0.0105409, df = 3.448, t(0.975) = 2.961
    assert row["gap_low"] == pytest.approx(-0.0878755, abs=1e-6)
    assert row["gap_high"] == pytest.approx(-0.0254578, abs=1e-6)
    assert row["interval"] == results.INTERVAL


def test_the_spd_curve_keeps_each_tokens_top_subcomponents():
    compare = pytest.importorskip("spd_compare")
    ci = torch.tensor([[0.9, 0.1, 0.5], [0.0, 0.7, 0.2]])
    kept = []
    curve = compare.spd_curve(ci, lambda c: kept.append(c.clone()) or float(c.sum()), [1, 2, 3, 4])
    assert list(curve) == [1, 2, 3]  # no k above the subcomponent count
    assert torch.equal(kept[0], torch.tensor([[0.9, 0.0, 0.0], [0.0, 0.7, 0.0]]))
    assert curve[2] == round(0.9 + 0.5 + 0.7 + 0.2, 3)


def test_a_constant_schedule_keeps_the_learning_rate():
    cfg = SimpleNamespace(lr=3e-4, lr_schedule="constant", steps=100)
    assert {train_spd.lr_at(cfg, s) for s in (0, 50, 99)} == {3e-4}
    cfg.lr_schedule = "cosine"
    assert train_spd.lr_at(cfg, 99) < train_spd.lr_at(cfg, 0) == 3e-4


def test_main_writes_the_seed_rows_from_each_runs_log_and_compare(tmp_path, monkeypatch):
    from click.testing import CliRunner

    results = _results()
    logs, analyses = tmp_path / "logs", tmp_path / "analyses"
    logs.mkdir()
    analyses.mkdir()
    curve = {"16": 0.1, "64": 0.4, "256": 0.7}
    kl = {"C": 0.16, "C1": 0.13, "C2": 0.15, "D": 0.09, "D1": 0.08, "D2": 0.10}
    compares = {}
    for seed, (run, value) in enumerate(kl.items()):
        row = {name: value for name in results.WEIGHTS} | {
            "step": 49_999,
            "kl_ci": value,
            "ce_unrecovered": value / 10,
            "l0": {"0.up": 64.0 + seed},
        }
        (logs / f"{run}.log").write_text(
            f"step 0: {json.dumps(row)}\nstep 1: {json.dumps(row)}\n"
            "L0.up: 12 of 24 subcomponents alive\n")  # fmt: skip
        compares[run] = f"{run}.json"
        (analyses / compares[run]).write_text(json.dumps({"layers": {"0.up": {
            "spd_explained_variance": 0.4, "spd_l0": 64.0 + seed if run[0] == "C" else 256.0 + seed,
            "spd_curve": curve, "best_neuron_cosine_median": 0.1,
            "share_best_neuron_cosine_over_0.7": 0.0, "drift_cosine_median": 0.5}}}))  # fmt: skip
    (analyses / "curves.json").write_text(json.dumps({"curves": {"0.up": curve}}))
    splits = {"sites": {}, "standing": {}, "copies": 4, "split_below": 0.5, "bins": [],
              "tokens": 1}  # fmt: skip
    (analyses / "splits.json").write_text(json.dumps(splits))
    monkeypatch.setattr(results, "ANALYSES", analyses)
    monkeypatch.setattr(results, "CURVES", "curves.json")
    monkeypatch.setattr(results, "SPLITS", "splits.json")
    monkeypatch.setattr(results, "LOGS", {run: f"{run}.log" for run in kl})
    monkeypatch.setattr(results, "COMPARES", {run: compares[run] for run in ("C", "D")})
    monkeypatch.setattr(results, "SEED_COMPARES",
                        {run: compares[run] for run in ("C1", "C2", "D1", "D2")})  # fmt: skip
    out = tmp_path / "results.jsonl"
    done = CliRunner().invoke(results.main, ["--logs", str(logs), "--out", str(out)])
    assert done.exit_code == 0, done.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    seeds = {row["metric"]: row for row in rows if row["kind"] == "seeds"}
    assert seeds["kl"]["C"]["values"] == [0.16, 0.13, 0.15]
    assert seeds["active_sites"]["D"]["values"] == [259.0, 260.0, 261.0]  # from the compares
    assert seeds["active_total"]["C"]["values"] == [64.0, 65.0, 66.0]  # from the logs
    assert [r["k"] for r in rows if r["kind"] == "seed_count"] == [64.0, 65.0, 66.0]
    (count,) = [r for r in rows if r["kind"] == "count"]
    assert set(count["fit"]) == {"C", "D"}  # the seed runs stay out of the seed-0 count rows
    assert {r["run"] for r in rows if r["kind"] == "site"} == set(kl)


def test_continuation_figure_draws_kl_and_objective_through_200k():
    figures = pytest.importorskip("figures_spd_input")
    rows = [
        {"kind": "seeds", "metric": "kl", "D": {"min": 0.084, "mean": 0.091, "max": 0.097}},
        {"kind": "seeds", "metric": "objective", "D": {"min": 4.22, "mean": 4.28, "max": 4.40}},
    ]
    for step in range(30_000, 50_000, 1_000):
        rows.append({"kind": "trace", "run": "D", "step": step, "kl": 0.10, "objective": 4.4})
        rows.append({"kind": "trace", "run": "C", "step": step, "kl": 0.16, "objective": 6.1})
    rows.append({"kind": "trace", "run": "D", "step": 49_999, "kl": 0.093, "objective": 4.35})
    rows.append({"kind": "trace", "run": "C", "step": 49_999, "kl": 0.158, "objective": 6.06})
    for step in range(50_000, 60_000, 1_000):
        rows.append({"kind": "trace", "run": "E", "step": step, "kl": 0.17, "objective": 6.1})
    rows.append({"kind": "trace", "run": "E", "step": 59_999, "kl": 0.162, "objective": 6.11})
    for step in range(60_000, 200_000, 10_000):
        rows.append({"kind": "trace", "run": "E2", "step": step, "kl": 0.12, "objective": 5.2})
    rows.append({"kind": "trace", "run": "E2", "step": 199_999, "kl": 0.095, "objective": 5.08})
    svg = figures.continuation(rows).render()
    assert "Whole-model KL" in svg
    assert "Whole-model objective" in svg
    assert "run D, 3 seeds (0.084–0.097)" in svg
    assert "run D, 3 seeds (4.22–4.40)" in svg
