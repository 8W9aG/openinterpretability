"""What two matched poles do to the next token, for the explanations-across-models paper (#3817)."""

import importlib.util
import json
import random
from pathlib import Path

import pytest
import torch
from click.testing import CliRunner

from openinterpretability.harness.hooks import NeuronHookRunner, ablate_pole
from openinterpretability.harness.readouts.lookahead import (
    next_token_logprobs,
    next_token_shift,
    output_token_projection,
)
from tests.conftest import VOCAB, FakeTokenizer


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


roles = _load("explanation_transfer_roles")
# Loading roles put scripts/ on sys.path.
stats = importlib.import_module("explanation_transfer_roles_stats")
TEXTS = ["abc", "hello there", "xy", "the cat sat", "q"]


@pytest.fixture
def runner(tiny_gpt2):
    return NeuronHookRunner(tiny_gpt2, FakeTokenizer())


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _record(root, pole, experiment, results):
    path = root / pole / f"{experiment}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"verdict": {"adversarial_test_results": results}}))
    return path


def _result(prompt, kind="positive_holdout", active=True):
    return {"prompt": prompt, "kind": kind, "expected_active": active}


def test_a_slug_parses_to_its_model_layer_neuron_and_pole():
    assert roles.parse_slug("Qwen--Qwen2.5-0.5B/L5/N3833-positive") == (
        "Qwen/Qwen2.5-0.5B", 5, 3833, "positive")  # fmt: skip
    with pytest.raises(ValueError, match="not a pole slug"):
        roles.parse_slug("Qwen--Qwen2.5-0.5B/L5/H3")


def test_only_passing_closest_matches_are_pairs_each_with_its_source_experiment(tmp_path):
    study = {"kind": "study", "class": "sister", "status": "VERIFIED", "tokenizer": "same",
             "pearson": 0.5, "protocol": "0.12", "balanced_accuracy": 0.9}  # fmt: skip
    results = _jsonl(tmp_path / "results.jsonl", [
        {"kind": "class", "class": "sister"},
        {**study, "source": "m--a/L1/N1-positive", "pole": "m--b/L2/N2-negative",
         "experiment": "E1"},
        {**study, "source": "m--a/L3/N3-positive", "pole": "m--b/L4/N4-positive",
         "experiment": "E2", "tokenizer": "cross", "pearson": 0.7},
        {**study, "source": "m--a/L5/N5-positive", "pole": "m--b/L6/N6-positive",
         "experiment": "E3", "status": "NEEDS_REVISION"},
        {**study, "source": "m--a/L5/N5-positive", "pole": "m--b/L7/N7-positive",
         "experiment": "E4", "class": "match"},
        {**study, "source": "m--a/L1/N1-positive", "pole": "m--b/L2/N2-negative",
         "experiment": "E1", "scope": "control"},
    ])  # fmt: skip
    reevaluated = _jsonl(tmp_path / "reev.jsonl", [
        {"pole": "m--b/L2/N2-negative", "experiment": "E1", "source_experiment": "S1"},
    ])  # fmt: skip
    control = _jsonl(tmp_path / "control.jsonl", [
        {"kind": "study", "source": "m--a/L3/N3-positive/S2",
         "record": "wiki/experiments/m--b/L4/N4-positive/E2.json"},
        {"kind": "stop", "source": "m--a/L3/N3-positive/S9"},
    ])  # fmt: skip
    pairs = roles.verified_pairs(results, reevaluated, control)
    assert pairs == [
        {"source": "m--a/L1/N1-positive", "source_experiment": "S1",
         "pole": "m--b/L2/N2-negative", "experiment": "E1", "tokenizer": "same",
         "pearson": 0.5},
        {"source": "m--a/L3/N3-positive", "source_experiment": "S2",
         "pole": "m--b/L4/N4-positive", "experiment": "E2", "tokenizer": "cross",
         "pearson": 0.7},
    ]  # fmt: skip


def test_a_pairs_texts_are_the_positive_prompts_of_both_studies_each_once(tmp_path):
    _record(tmp_path, "m--a/L1/N1-positive", "S1", [
        _result("one"), _result("no", kind="hard_negative", active=False),
        _result("shared", kind="hard_negative"), _result("cf", kind="counterfactual"),
    ])  # fmt: skip
    _record(tmp_path, "m--b/L2/N2-negative", "E1", [_result("shared"), _result("two")])
    pair = {"source": "m--a/L1/N1-positive", "source_experiment": "S1",
            "pole": "m--b/L2/N2-negative", "experiment": "E1"}  # fmt: skip
    assert roles.pair_texts(pair, tmp_path) == ["one", "shared", "two"]


def test_vocabularies_share_only_strings_that_both_can_compare():
    table = {0: "a", 1: "", 2: "x�", 3: "a", 4: " b", 5: "c"}
    strings = stats.vocab_strings(lambda ids: table[ids[0]], 6)
    assert strings == ["a", None, None, None, " b", "c"]
    assert stats.shared_index(strings, [" b", None, "a", "z"]) == ([0, 4], [2, 0])


def test_correlations_and_percentiles():
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert stats.pearson(x, 2 * x + 1) == 1.0
    assert stats.pearson(x, -x) == -1.0
    assert stats.pearson(x, torch.zeros(4)) == 0.0
    assert stats.spearman(x, x**3) == 1.0
    assert stats.spearman(x, torch.tensor([4.0, 1.0, 3.0, 2.0])) == -0.4
    assert stats.percentile(0.5, [0.1, 0.5, 0.9, 0.2]) == 0.5
    assert stats.percentile(1.0, [0.1, 0.5]) == 1.0
    assert stats.percentile(0.5, []) is None


def test_random_poles_are_seeded_and_inside_the_model():
    widths = [3, 5]
    first = roles.random_poles(random.Random(1), widths)
    units = [next(first) for _ in range(200)]
    again = roles.random_poles(random.Random(1), widths)
    assert units == [next(again) for _ in range(200)]
    assert {layer for layer, _, _ in units} == {0, 1}
    assert all(0 <= n < widths[layer] for layer, n, _ in units)
    assert {pole for _, _, pole in units} == {"positive", "negative"}
    assert max(n for layer, n, _ in units if layer == 1) == 4


def test_top_strings_skip_tokens_that_cannot_be_compared():
    scores = torch.tensor([0.1, 0.9, 0.5, 0.7, 0.8])
    assert stats.top_strings(scores, ["a", None, "c", "d"], k=2) == ["d", "c"]
    assert stats.top_strings(scores, ["a", None], k=3) == ["a"]


def test_direct_scores_are_the_logit_lens_with_the_poles_sign(runner):
    positive = roles.direct_scores(runner, 1, 3, "positive")
    assert positive.shape == (VOCAB,)
    assert torch.equal(roles.direct_scores(runner, 1, 3, "negative"), -positive)
    top = output_token_projection(runner, 1, 3, "positive", k=1)[0]
    assert positive.argmax().item() == top[0]
    assert positive.max().item() == pytest.approx(top[1], rel=1e-5)


def test_a_cached_clean_pass_gives_the_same_shift(runner):
    ablation = {"interventions": {1: ablate_pole(3, "positive")}}
    kl, shift = next_token_shift(runner, TEXTS, ablation)
    cached = next_token_shift(runner, TEXTS, ablation, clean=next_token_logprobs(runner, TEXTS))
    assert float(kl) > 0
    assert torch.allclose(cached[0], kl) and torch.allclose(cached[1], shift)


def test_the_chunked_shift_is_the_mean_over_all_positions(runner, monkeypatch):
    monkeypatch.setattr(roles, "CHUNK", 2)
    clean = roles.clean_logprobs(runner, TEXTS)
    assert [c.shape[0] for c in clean] == [14, 13, 1]
    kl, shift = roles.ablation_shift(runner, TEXTS, clean, 1, 3, "positive")
    ablation = {"interventions": {1: ablate_pole(3, "positive")}}
    whole_kl, whole = next_token_shift(runner, TEXTS, ablation)
    assert kl == pytest.approx(float(whole_kl), rel=0.05)  # the tiny model's KL is about 1e-6
    assert torch.allclose(shift, whole, atol=1e-6)


def _row(tokenizer, direct, control, pct, ablation=None, a_control=None, a_pct=None):
    return {"kind": "pair", "tokenizer": tokenizer, "direct": direct,
            "direct_control_median": control, "direct_percentile": pct, "ablation": ablation,
            "ablation_control_median": a_control, "ablation_percentile": a_pct}  # fmt: skip


def test_summary_counts_pairs_above_their_controls():
    rows = [_row("same", 0.5, 0.0, 1.0, 0.4, 0.1, 0.95),
            _row("same", 0.1, 0.2, 0.3, 0.2, 0.0, 0.9),
            _row("cross", 0.3, 0.0, 0.96)]  # fmt: skip
    direct = stats.summary(rows, "direct")
    assert direct == {"measure": "direct", "pairs": 3, "median_matched": 0.3,
                      "median_control": 0.0, "above_control_median": 2,
                      "above_95th_percentile": 2, "sign_test_p": 1.0}  # fmt: skip
    assert stats.summary(rows, "ablation")["pairs"] == 2
    groups = [(r["measure"], r["tokenizer"], r["pairs"]) for r in stats.summary_rows(rows)]
    assert groups == [("direct", "all", 3), ("direct", "same", 2), ("direct", "cross", 1),
                      ("ablation", "all", 2), ("ablation", "same", 2)]  # fmt: skip


def _small(monkeypatch):
    monkeypatch.setattr(roles, "DIRECT_CONTROLS", 5)
    monkeypatch.setattr(roles, "ABLATION_CONTROLS", 3)
    monkeypatch.setattr(roles, "MAX_DRAWS", 6)
    monkeypatch.setattr(roles, "MIN_KL", 0.0)  # the tiny model's effects are about 1e-6


PAIR = {"source": "m--a/L0/N1-positive", "source_experiment": "S", "pole": "m--b/L1/N3-negative",
        "experiment": "E", "tokenizer": "same", "pearson": 0.4}  # fmt: skip


def _source(runner):
    clean = roles.clean_logprobs(runner, TEXTS)
    return (roles.direct_scores(runner, 0, 1, "positive"),
            roles.ablation_shift(runner, TEXTS, clean, 0, 1, "positive"))  # fmt: skip


def test_a_pairs_row_compares_the_tested_pole_and_its_controls_with_the_source(runner, monkeypatch):
    _small(monkeypatch)
    strings = stats.vocab_strings(FakeTokenizer().decode, VOCAB)
    widths = [runner.mlp_width(layer) for layer in range(runner.n_layers)]
    draws = iter([(1, 3, "negative")] + [(layer, n, "positive") for layer in (0, 1)
                                          for n in range(10)])  # fmt: skip
    monkeypatch.setattr(roles, "random_poles", lambda rng, w: draws)
    row = roles.compare(PAIR, TEXTS, _source(runner), runner, widths,
                        {"m/a": strings, "m/b": strings},
                        {"m/a": "float32", "m/b": "float32"})  # fmt: skip
    assert row["kind"] == "pair" and row["pole"] == PAIR["pole"] and row["texts"] == 5
    assert row["shared_tokens"] == VOCAB
    assert -1 <= row["direct"] <= 1 and 0 <= row["direct_percentile"] <= 1
    assert row["ablation_draws"] == 3 and row["ablation_controls"] == 3
    assert row["ablation_percentile"] in {0.0, 0.3333, 0.6667, 1.0}
    assert row["ablation_kl_pole"] > 0 and len(row["top_direct_pole"]) == stats.TOP
    # The tested pole itself is never its own control: the first draw was skipped.
    expected = [roles.spearman(_source(runner)[0], roles.direct_scores(runner, 0, n, "positive"))
                for n in range(5)]  # fmt: skip
    assert row["direct_control_median"] == sorted(expected)[2]


def test_a_pair_with_no_measurable_control_has_no_ablation_percentile(runner, monkeypatch):
    _small(monkeypatch)
    monkeypatch.setattr(roles, "MIN_KL", 1e9)
    strings = stats.vocab_strings(FakeTokenizer().decode, VOCAB)
    widths = [runner.mlp_width(layer) for layer in range(runner.n_layers)]
    row = roles.compare(PAIR, TEXTS, _source(runner), runner, widths,
                        {"m/a": strings, "m/b": strings},
                        {"m/a": "float32", "m/b": "bfloat16"})  # fmt: skip
    assert row["ablation_draws"] == 6 and row["ablation_controls"] == 0
    assert row["ablation_control_median"] is None and row["ablation_percentile"] is None
    assert row["dtype_pole"] == "bfloat16"


class _Tokenizer(FakeTokenizer):
    def __len__(self):
        return VOCAB


PAIR2 = {**PAIR, "pole": "m--c/L1/N2-positive", "experiment": "F", "tokenizer": "cross"}


def test_main_resumes_and_writes_the_pairs_in_order_then_the_summaries(runner, tmp_path,
                                                                     monkeypatch):  # fmt: skip
    _small(monkeypatch)
    monkeypatch.chdir(tmp_path)
    root = Path("wiki/experiments")
    _record(root, PAIR["source"], "S", [_result(t) for t in TEXTS[:3]])
    _record(root, PAIR["pole"], "E", [_result(t) for t in TEXTS[2:]])
    _record(root, PAIR2["pole"], "F", [_result(t) for t in TEXTS[1:]])
    study = {"kind": "study", "class": "sister", "status": "VERIFIED"}
    results = _jsonl(Path("results.jsonl"), [{**study, **PAIR}, {**study, **PAIR2}])
    monkeypatch.setattr(roles, "RESULTS", results)
    monkeypatch.setattr(roles, "REEVALUATED", _jsonl(Path("reev.jsonl"), [
        {"pole": p["pole"], "experiment": p["experiment"], "source_experiment": "S"}
        for p in (PAIR, PAIR2)]))  # fmt: skip
    monkeypatch.setattr(roles, "CONTROL", _jsonl(Path("control.jsonl"), []))
    loads = []

    def load(model, device, dtype, *rest):
        loads.append((model, dtype))
        return runner

    monkeypatch.setattr("openinterpretability.cli._load_runner", load)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda name: _Tokenizer())
    out = tmp_path / "out" / "roles.jsonl"
    base = ["--out", str(out), "--device", "cpu", "--bfloat16", "m/b"]

    result = CliRunner().invoke(roles.main, [*base, "--model", "m/b"])
    assert result.exit_code == 0, result.output
    assert loads == [("m/a", "float32"), ("m/b", "bfloat16")]
    assert "source m--a/L0/N1-positive" in result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["pair"] + ["summary"] * 4
    assert rows[0]["texts"] == 5 and rows[0]["dtype_pole"] == "bfloat16"
    assert rows[0]["ablation_kl_control_median"] > 0
    assert [(r["measure"], r["tokenizer"]) for r in rows[1:]] == [
        ("direct", "all"),
        ("direct", "same"),
        ("ablation", "all"),
        ("ablation", "same"),
    ]

    loads.clear()  # the next run measures only the second pair, the one in shard 1 of 2
    result = CliRunner().invoke(roles.main, [*base, "--shard", "1/2"])
    assert result.exit_code == 0, result.output
    assert loads == [("m/a", "float32"), ("m/c", "float32")]
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["kind"], r.get("pole")) for r in rows[:3]] == [
        ("pair", PAIR["pole"]), ("pair", PAIR2["pole"]), ("summary", None)]  # fmt: skip
    assert rows[1]["texts"] == 5  # TEXTS[:3] of the source and TEXTS[1:] of the study
    assert {r["tokenizer"] for r in rows[2:]} == {"all", "same", "cross"}

    loads.clear()  # nothing is left, so no model loads and the rows stay the same
    before = out.read_text()
    result = CliRunner().invoke(roles.main, base)
    assert result.exit_code == 0, result.output
    assert loads == [] and out.read_text() == before
