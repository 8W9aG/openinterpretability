"""Registry coverage with simulated activations (coverage_simulation.py, #3487)."""

import json

import pytest
import torch

from openinterpretability.coverage import keep_poles, layer_row, mean_loss, windows
from openinterpretability.coverage_simulation import (
    SCALE,
    emit_prompts,
    pole_name,
    read_answer,
    show_window,
    simulated_layer,
    simulation_prompt,
    typical_activations,
    verified_explanations,
    with_simulated,
)
from tests.test_coverage import TEXTS


def answer(path, rows):
    path.write_text(json.dumps({"activations": rows}))
    return path


def test_pole_name_and_window_display():
    assert pole_name(3, 117, "negative") == "L3-N117-negative"
    assert show_window(["The", " cat", "\n"]) == "[0]The[1] cat[2]⏎"


def test_the_prompt_has_the_explanation_pole_answer_and_numbered_tokens():
    prompt = simulation_prompt("Fires on cats.", "negative", [["a", "b"], ["c"]], "out/x.json")
    assert "Fires on cats." in prompt and "one negative pole" in prompt
    assert "`out/x.json`" in prompt and f"integer from 1 to {SCALE}" in prompt
    assert "Text 0:\n<" in prompt and "[0]a[1]b" in prompt and "Text 1:" in prompt
    assert "[0]c" in prompt and ">\n\nText 1:\n<" in prompt


def test_emit_prompts_writes_one_per_pole_in_the_chosen_layers(tmp_path):
    found = {(0, 9, "positive"): ("On d.", 1.0), (1, 4, "positive"): ("Fires on a.", 2.0),
             (1, 4, "negative"): ("On b.", 1.0), (2, 0, "positive"): ("On c.", 1.0)}  # fmt: skip
    sim = tmp_path / "new" / "sim"  # its parent doesn't exist yet
    assert emit_prompts([["a"]], found, {1}, sim) == 2
    names = sorted(p.name for p in sim.iterdir())
    assert names == ["L1-N4-negative.prompt.md", "L1-N4-positive.prompt.md"]
    text = (sim / "L1-N4-negative.prompt.md").read_text()
    assert "On b." in text and str(sim / "L1-N4-negative.json") in text


def test_read_answer_fills_the_listed_tokens(tmp_path):
    rows = [{"text": 0, "token": 0, "value": 0}, {"text": 1, "token": 2, "value": SCALE}]
    got = read_answer(answer(tmp_path / "a.json", rows), 2, 3)
    assert got.tolist() == [[0, 0, 0], [0, 0, SCALE]]
    assert read_answer(answer(tmp_path / "b.json", []), 1, 1).tolist() == [[0]]


@pytest.mark.parametrize(
    "content, error",
    [
        (None, "no answer"),
        ("not json", "not an answer"),
        ('{"other": []}', "not an answer"),
        ("[1]", "not an answer"),
        ('{"activations": [{"text": 0, "token": 0, "value": 1.5}]}', "integer"),
        ('{"activations": [{"text": 0, "token": 0}]}', "integer"),
        ('{"activations": [{"text": -1, "token": 0, "value": 1}]}', "out of range"),
        ('{"activations": [{"text": 2, "token": 0, "value": 1}]}', "out of range"),
        ('{"activations": [{"text": 0, "token": -1, "value": 1}]}', "out of range"),
        ('{"activations": [{"text": 0, "token": 3, "value": 1}]}', "out of range"),
        ('{"activations": [{"text": 0, "token": 0, "value": -1}]}', "out of range"),
        ('{"activations": [{"text": 0, "token": 0, "value": 11}]}', "out of range"),
    ],
)
def test_read_answer_refuses_a_bad_answer(tmp_path, content, error):
    path = tmp_path / "a.json"
    if content is not None:
        path.write_text(content)
    with pytest.raises(ValueError, match=error):
        read_answer(path, 2, 3)


def test_simulated_layer_scales_signs_and_sums_the_poles(tmp_path):
    found = {(1, 0, "positive"): ("", 2.0), (1, 0, "negative"): ("", 4.0),
             (1, 2, "negative"): ("", 1.0), (0, 1, "positive"): ("", 9.0)}  # fmt: skip
    answer(tmp_path / "L1-N0-positive.json", [{"text": 0, "token": 0, "value": 5}])
    answer(tmp_path / "L1-N0-negative.json", [{"text": 0, "token": 1, "value": 10}])
    answer(tmp_path / "L1-N2-negative.json", [{"text": 0, "token": 0, "value": 2}])
    got = simulated_layer(tmp_path, 1, found, (1, 2, 3))
    assert got.shape == (1, 2, 3)
    assert torch.allclose(got[0], torch.tensor([[1.0, 0.0, -0.2], [-4.0, 0.0, 0.0]]))
    # A pole whose record has no max_activation can't be simulated.
    with pytest.raises(ValueError, match="L1-N0-positive: the record has no max_activation"):
        simulated_layer(tmp_path, 1, {(1, 0, "positive"): ("", None)}, (1, 2, 3))
    with pytest.raises(ValueError, match="no answer"):
        simulated_layer(tmp_path, 0, found, (1, 2, 3))


def test_typical_activations_medians_the_magnitude_of_each_pole():
    from types import SimpleNamespace

    acts = torch.tensor([[[1.0, -2.0], [3.0, -4.0]]])
    runner = SimpleNamespace(layer_activations=lambda ids, layers: {0: acts, 1: acts})
    found = {
        (0, 0, "positive"): ("", 1.0),
        (0, 1, "negative"): ("", 1.0),
        (1, 0, "positive"): ("", 1.0),
    }
    got = typical_activations(runner, torch.tensor([[5, 6]]), 0, found, 1)
    assert got == {(0, 0, "positive"): 2.0, (0, 1, "negative"): 3.0}
    got = typical_activations(runner, torch.tensor([[5, 6]]), 1, found, 1)
    assert got == {(1, 0, "positive"): 2.0}


def test_simulated_layer_averages_answers_and_fills_the_typical_value(tmp_path):
    found = {(1, 0, "positive"): ("", 2.0), (1, 1, "negative"): ("", 4.0)}
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()
    answer(first / "L1-N0-positive.json", [{"text": 0, "token": 0, "value": 4}])
    answer(second / "L1-N0-positive.json", [{"text": 0, "token": 0, "value": 8}])
    answer(first / "L1-N1-negative.json", [{"text": 0, "token": 0, "value": 5}])
    answer(second / "L1-N1-negative.json", [{"text": 0, "token": 0, "value": 5}])
    got = simulated_layer([first, second], 1, found, (1, 2, 2))
    assert torch.allclose(got[0], torch.tensor([[1.2, -2.0], [0.0, 0.0]]))
    typical = {(1, 0, "positive"): 0.5, (1, 1, "negative"): 0.3}
    got = simulated_layer(first, 1, found, (1, 2, 2), typical=typical)
    assert torch.allclose(got[0], torch.tensor([[0.8, -2.0], [0.5, -0.3]]))
    with pytest.raises(ValueError, match="L1-N0-positive: no typical activation"):
        simulated_layer(first, 1, found, (1, 2, 2), typical={(1, 1, "negative"): 0.3})


def test_with_simulated_sets_the_kept_poles_and_ablates_the_rest():
    means = (torch.tensor([0.5, 0.5]), torch.tensor([-0.5, -0.5]))
    keep = {(0, "positive")}
    simulated = torch.tensor([[[3.0, 9.0]], [[0.0, 9.0]]])  # [windows=2, tokens=1, width=2]
    act = torch.tensor([[[2.0, -3.0]]])
    hook = with_simulated(keep_poles(means, keep, 2), simulated, keep, 2)
    # Neuron 0: simulated positive part 3, negative part at its mean. Neuron 1: both means.
    assert hook(act).tolist() == [[[3.0 - 0.5, 0.0]]]
    assert hook(act).tolist() == [[[0.0 - 0.5, 0.0]]]  # the next window
    with pytest.raises(ValueError, match="the hook saw 3 windows; the simulation has 2"):
        hook(act)


def test_with_simulated_follows_the_activations_device_and_dtype():
    simulated = torch.zeros(1, 3, 2)
    act = torch.zeros(1, 3, 2, dtype=torch.float16, device="meta")
    out = with_simulated(lambda a: a, simulated, {(0, "negative")}, 2)(act)
    assert out.device.type == "meta" and out.dtype == torch.float16


@pytest.mark.parametrize("ablation", ["mean", "resample"])
def test_simulating_every_pole_with_its_real_value_recovers_everything(toy_runner, ablation):
    fit, test = windows(toy_runner, TEXTS, 4, 16, seed=0)
    width = toy_runner.mlp_width(1)
    everything = {(i, p) for i in range(width) for p in ("positive", "negative")}
    real = toy_runner.layer_activations(test, [1])[1].float().cpu()
    clean = mean_loss(toy_runner, test, batch=2)
    row = layer_row(toy_runner, fit, test, 1, everything, clean, 2, 0, draws=1,
                    ablation=ablation, simulated=real)  # fmt: skip
    assert row["loss_kept_simulated"] == pytest.approx(clean, abs=1e-5)
    assert row["recovered_simulated"] == pytest.approx(row["recovered"], abs=1e-4)
    zero = layer_row(toy_runner, fit, test, 1, everything, clean, 2, 0, draws=1,
                     ablation=ablation, simulated=torch.zeros_like(real))  # fmt: skip
    assert zero["loss_kept_simulated"] != pytest.approx(clean, abs=1e-5)
    plain = layer_row(toy_runner, fit, test, 1, everything, clean, 2, 0, draws=1)
    assert "recovered_simulated" not in plain


def test_layer_row_keeps_each_named_simulation_arm(toy_runner):
    fit, test = windows(toy_runner, TEXTS, 4, 16, seed=0)
    keep = {(0, "positive")}
    real = toy_runner.layer_activations(test, [0])[0].float().cpu()
    clean = mean_loss(toy_runner, test, batch=2)
    row = layer_row(toy_runner, fit, test, 0, keep, clean, 2, 0, draws=1,
                    ablation="mean", simulated={"simulated": real, "mean": real,
                                                "typical": torch.zeros_like(real)})  # fmt: skip
    assert row["loss_kept_simulated"] == pytest.approx(row["loss_kept_simulated_mean"])
    assert row["loss_kept_simulated_typical"] != pytest.approx(row["loss_kept_simulated"])
    assert row["recovered_simulated"] == pytest.approx(row["recovered_simulated_mean"])
    assert row["recovered_simulated_typical"] != pytest.approx(row["recovered_simulated"])


def test_verified_explanations_come_from_the_lead_record(tmp_path, record):
    from tests.test_compiler import experiment

    rows = [
        experiment(record, idx=117, status="VERIFIED", counts=(10, 0, 5, 0), text="Cats."),
        experiment(record, idx=9, status="REJECTED", counts=(3, 3, 1, 3)),
    ]
    folder = tmp_path / "experiments"
    folder.mkdir()
    for i, row in enumerate(rows):
        (folder / f"{i}.json").write_text(row.model_dump_json())
    got = verified_explanations("Qwen/Qwen2.5-0.5B", tmp_path)
    assert got == {(3, 117, "positive"): ("Cats.", record.submission.max_activation)}
