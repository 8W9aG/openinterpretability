"""``scripts/neuron_development.py``: VERIFIED poles through Pythia's checkpoints (#3376)."""

import importlib.util
import json
import math
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "neuron_development", Path(__file__).parents[1] / "scripts" / "neuron_development.py"
)
nd = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(nd)


def test_pass_rate_counts_only_the_measured_probes_of_one_kind():
    strengths = [1.0, 0.1, None, 0.9, 0.0]
    expected = [True, True, True, False, False]
    assert nd.pass_rate(strengths, expected, 0.5, want=True) == 0.5  # 1.0 passes, 0.1 fails
    assert nd.pass_rate(strengths, expected, 0.5, want=False) == 0.5  # 0.0 passes, 0.9 fails
    assert math.isnan(nd.pass_rate([None], [True], 0.5, want=True))


def test_pearson_is_nan_for_a_constant_list():
    assert nd.pearson([1, 2, 3], [2, 4, 6]) == 1.0
    assert math.isnan(nd.pearson([1, 1, 1], [1, 2, 3]))


def test_a_pole_is_born_when_it_holds_and_correlates_from_then_on():
    rows = [
        {"step": 0, "r_final": 0.1, "holds": False},
        {"step": 512, "r_final": 0.9, "holds": True},
        {"step": 1000, "r_final": 0.7, "holds": True},  # dips: not yet formed
        {"step": 2000, "r_final": 0.85, "holds": True},
        {"step": 4000, "r_final": 1.0, "holds": True},
    ]
    assert nd.born_at(rows) == 2000
    assert nd.born_at([{"step": 0, "r_final": 1.0, "holds": False}]) is None


def test_a_pole_is_taken_only_when_its_newest_record_is_verified(tmp_path):
    # #4881: a later REJECTED record leaves the pole out, though an older one is VERIFIED.
    for pole, statuses in (("N5-positive", ("VERIFIED", "VERIFIED", "REJECTED")),
                           ("N7-positive", ("REJECTED", "VERIFIED"))):  # fmt: skip
        folder = tmp_path / "experiments" / nd.SLUG / "L1" / pole
        folder.mkdir(parents=True)
        for month, status in enumerate(statuses, start=1):
            name = f"20260{month}01T000000Z"
            record = {"verdict": {"status": status}, "submission": {"n": name}}
            (folder / f"{name}.json").write_text(json.dumps(record))
    (record,) = nd.verified_records(tmp_path)
    assert record["submission"]["n"] == "20260201T000000Z"
    assert record["_slug"] == f"{nd.SLUG}/L1/N7-positive"
    assert nd.left_out(tmp_path) == ["L1/N5-positive"]


def test_each_row_correlates_with_the_checkpoint_before():
    record = {
        "_slug": "s",
        "verdict": {
            "adversarial_test_results": [],
            "policy": {"min_specificity": 0.8, "min_sensitivity": 0.6},
        },
        "submission": {"max_activation": 1.0},
    }
    by_step = {0: {"s": [1.0, 2.0, 3.0]}, 1: {"s": [1.0, 2.0, 4.0]}, 2: {"s": [3.0, 2.0, 1.0]}}
    rows = nd.measure_pole(record, by_step, (0, 1, 2), 3)
    assert [r["r_prev"] for r in rows][0] is None
    assert rows[1]["r_prev"] > 0.9 and rows[2]["r_prev"] < -0.9


def test_a_second_probe_set_replaces_the_records_probes(tmp_path):
    # #5556: a pole with a ProbeSet file is measured on it; a pole without one is left out.
    def record(pole):
        result = {"kind": "hard_negative", "prompt": "old", "expected_active": False}
        return {"_slug": f"{nd.SLUG}/L4/{pole}",
                "verdict": {"adversarial_test_results": [result]}}  # fmt: skip

    probes = [{"text": "new on", "rationale": "", "expected_active": True},
              {"text": "new off", "rationale": "", "expected_active": False}]  # fmt: skip
    (tmp_path / "L4-N216-positive.probes.json").write_text(json.dumps({"probes": probes}))
    first = record("N216-positive")
    (taken,) = nd.with_probe_set([first, record("N7-positive")], tmp_path)
    assert taken["_slug"].endswith("L4/N216-positive")
    assert nd.probes_of(taken) == [("new on", True), ("new off", False)]
    assert nd.probes_of(first) == [("old", False)]  # the record itself is not changed


def test_another_run_reads_only_its_own_records(tmp_path):
    # #5713: a PolyPythias seed's records sit beside seed 0's, and each run reads its own.
    seed = nd.slug_of("EleutherAI/pythia-70m-seed1")
    assert seed == "EleutherAI--pythia-70m-seed1"
    for slug, status in ((nd.SLUG, "VERIFIED"), (seed, "VERIFIED"), (seed, "REJECTED")):
        neuron = "N3-positive" if status == "VERIFIED" else "N9-positive"
        folder = tmp_path / "experiments" / slug / "L2" / neuron
        folder.mkdir(parents=True, exist_ok=True)
        record = {"verdict": {"status": status}, "submission": {"slug": slug}}
        (folder / "20260101T000000Z.json").write_text(json.dumps(record))
    (record,) = nd.verified_records(tmp_path, seed)
    assert record["_slug"] == f"{seed}/L2/N3-positive"
    assert record["submission"]["slug"] == seed
    assert nd.left_out(tmp_path, seed) == []
    (original,) = nd.verified_records(tmp_path)
    assert original["_slug"] == f"{nd.SLUG}/L2/N3-positive"


def test_a_probe_set_is_found_by_the_runs_own_slug(tmp_path):
    seed = nd.slug_of("EleutherAI/pythia-70m-seed1")
    probes = [{"text": "on", "rationale": "", "expected_active": True}]
    (tmp_path / "L2-N3-positive.probes.json").write_text(json.dumps({"probes": probes}))
    record = {"_slug": f"{seed}/L2/N3-positive", "verdict": {"adversarial_test_results": []}}
    (taken,) = nd.with_probe_set([record], tmp_path, seed)
    assert nd.probes_of(taken) == [("on", True)]
    assert nd.with_probe_set([record], tmp_path) == []  # seed 0's slug does not match


def test_parse_revisions_defaults_and_steps():
    assert nd.parse_revisions(()) == [(s, f"step{s}") for s in nd.STEPS]
    assert nd.parse_revisions((), (16000, 0)) == [(0, "step0"), (16000, "step16000")]


def test_parse_revisions_parses_and_sorts_explicit_pairs():
    got = nd.parse_revisions(
        ("1931211=main", "0=stage1-step0-tokens0B", "300=stage1-step300-tokens1B")
    )
    assert got == [
        (0, "stage1-step0-tokens0B"),
        (300, "stage1-step300-tokens1B"),
        (1931211, "main"),
    ]


def test_parse_revisions_rejects_bad_inputs():
    import click
    import pytest

    with pytest.raises(click.UsageError, match="Pass either --step or --revision"):
        nd.parse_revisions(("0=main",), (0,))
    with pytest.raises(click.BadParameter, match="Expected STEP=REVISION"):
        nd.parse_revisions(("main",))
    with pytest.raises(click.BadParameter, match="Invalid step"):
        nd.parse_revisions(("abc=main",))
    with pytest.raises(click.BadParameter, match="non-negative STEP and REVISION"):
        nd.parse_revisions(("-1=main",))
    with pytest.raises(click.BadParameter, match="non-negative STEP and REVISION"):
        nd.parse_revisions(("0=  ",))
    with pytest.raises(click.BadParameter, match="Duplicate step 0"):
        nd.parse_revisions(("0=a", "0=b"))


def test_shared_window_strengths_matches_peak_strength():
    from types import SimpleNamespace

    import torch

    from openinterpretability.core.schemas import NeuronIdentifier
    from openinterpretability.harness.units import NeuronUnit, peak_strength

    acts_by_text = {
        "a b": {0: torch.tensor([[[1.0, -3.0], [2.5, 0.5]]]), 2: torch.tensor([[[-4.0], [0.2]]])},
        "x": {0: torch.tensor([[[0.4, -2.0]]]), 2: torch.tensor([[[-1.5]]])},
    }
    calls = []

    def layer_activations(text, layers):
        calls.append((text, tuple(layers)))
        return {layer: acts_by_text[text][layer] for layer in layers}

    def neuron_activations(text, layer, idx, pole):
        from openinterpretability.harness.hooks import pole_strength

        return pole_strength(acts_by_text[text][layer][..., idx], pole)

    runner = SimpleNamespace(
        layer_activations=layer_activations, neuron_activations=neuron_activations
    )
    u_pos = NeuronUnit(NeuronIdentifier(model_name="m", layer=0, neuron_idx=0, pole="positive"))
    u_neg = NeuronUnit(
        NeuronIdentifier(model_name="m", layer=2, neuron_idx=0, pole="negative"), skip_first=True
    )
    assert nd.shared_window_strengths(runner, [], ["a b"]) == {}
    got = nd.shared_window_strengths(runner, [("pos", u_pos), ("neg", u_neg)], ["a b", "x"])
    assert calls == [("a b", (0, 2)), ("x", (0, 2))]
    assert got["pos"] == [peak_strength(runner, u_pos, "a b"), peak_strength(runner, u_pos, "x")]
    assert got["neg"] == [peak_strength(runner, u_neg, "a b"), peak_strength(runner, u_neg, "x")]
    assert got["neg"] == [0.0, None]


def test_assemble_rows_handles_revisions_and_non_pythia_models():
    record = {
        "_slug": "m/L0/N1-positive",
        "submission": {"max_activation": 2.0, "natural_language_explanation": "fires on x"},
        "verdict": {
            "policy": {"min_specificity": 0.8, "min_sensitivity": 0.6},
            "adversarial_test_results": [
                {"kind": "hard_negative", "prompt": "n", "expected_active": False},
                {"kind": "positive_holdout", "prompt": "p", "expected_active": True},
            ],
        },
    }
    by_step = {
        0: {"m/L0/N1-positive": [0.1, 0.2, 0.0, 1.0]},
        10: {"m/L0/N1-positive": [0.1, 2.0, 0.0, 1.0]},
    }
    with_rev = nd.assemble_rows(
        {"table": "selection"},
        "allenai/OLMo-2-0425-1B",
        [record],
        by_step,
        [(0, "rev0"), (10, "rev10")],
        {0: 10.0, 10: 3.1},
        2,
        True,
    )
    assert [r["table"] for r in with_rev] == ["selection", "pole", "pole", "born", "loss", "loss"]
    assert with_rev[-1] == {"table": "loss", "step": 10, "loss": 3.1, "revision": "rev10"}
    without_rev = nd.assemble_rows(
        {"table": "selection"},
        nd.MODEL,
        [record],
        by_step,
        [(0, "step0"), (10, "step10")],
        {0: 10.0, 10: 3.1},
        2,
        False,
    )
    assert [r["table"] for r in without_rev][:2] == ["selection", "first"]
    assert without_rev[-1] == {"table": "loss", "step": 10, "loss": 3.1}
