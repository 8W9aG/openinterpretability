"""Registry coverage: mean-ablating the poles that aren't VERIFIED (coverage.py)."""

import pytest
import torch

from openinterpretability.coverage import (
    fit_rows,
    keep_poles,
    layer_row,
    mean_loss,
    pole_means,
    random_poles,
    recovered,
    resample_poles,
    windows,
)

TEXTS = ["abcdefghijklmnopqrstuvwxyz" * 2 + str(i) for i in range(12)]


def test_keep_poles_keeps_only_the_named_parts():
    means = (torch.tensor([0.5, 0.5]), torch.tensor([-0.5, -0.5]))
    act = torch.tensor([[2.0, -3.0], [-1.0, 4.0]])
    out = keep_poles(means, {(0, "positive"), (1, "negative")}, 2)(act)
    # Neuron 0 keeps its positive part, neuron 1 its negative part. The rest is the mean.
    assert out.tolist() == [[2.0 - 0.5, 0.5 - 3.0], [0.0 - 0.5, 0.5 + 0.0]]
    assert keep_poles(means, set(), 2)(act).tolist() == [[0.0, 0.0], [0.0, 0.0]]


def test_recovered_share():
    assert recovered(clean=2.0, ablated=3.0, kept=2.25) == pytest.approx(0.75)
    assert recovered(clean=2.0, ablated=2.0, kept=2.0) is None  # nothing to recover


def test_random_poles_match_the_count_and_avoid_the_verified():
    verified = {(0, "positive"), (3, "negative")}
    drawn = random_poles(verified, 5, seed=1)
    assert len(drawn) == 2 and not drawn & verified
    assert drawn == random_poles(verified, 5, seed=1)
    everything = {(i, p) for i in range(2) for p in ("positive", "negative")}
    assert random_poles(everything, 2, seed=1) == set()  # no other poles to draw


def test_windows_are_disjoint_and_need_enough_text(toy_runner):
    fit, test = windows(toy_runner, TEXTS, 4, 16, seed=0)
    assert fit.shape == test.shape == (4, 16)
    with pytest.raises(ValueError):
        windows(toy_runner, TEXTS, 7, 16, seed=0)


def test_keeping_every_pole_recovers_everything(toy_runner):
    fit, test = windows(toy_runner, TEXTS, 4, 16, seed=0)
    width = toy_runner.mlp_width(1)
    everything = {(i, p) for i in range(width) for p in ("positive", "negative")}
    clean = mean_loss(toy_runner, test, batch=2)
    row = layer_row(toy_runner, fit, test, 1, everything, clean, batch=2, seed=0)
    assert row["loss_kept_verified"] == pytest.approx(clean, abs=1e-5)
    if row["loss_ablated"] > clean:
        assert row["recovered"] == pytest.approx(1.0, abs=1e-4)


def test_a_layer_without_verified_poles_has_no_share(toy_runner):
    fit, test = windows(toy_runner, TEXTS, 4, 16, seed=0)
    clean = mean_loss(toy_runner, test, batch=2)
    row = layer_row(toy_runner, fit, test, 0, set(), clean, batch=2, seed=0)
    assert "recovered" not in row and row["verified_poles"] == 0


def test_verified_poles_are_the_standing_verified_ones_of_the_model(tmp_path, record):
    from openinterpretability.coverage import verified_poles
    from tests.test_compiler import experiment

    other = record.submission.identifier.model_copy(update={"model_name": "other/model"})
    elsewhere = record.model_copy(
        update={"submission": record.submission.model_copy(update={"identifier": other})}
    )
    rows = [
        experiment(record, idx=117, status="VERIFIED", counts=(10, 0, 5, 0)),
        experiment(record, idx=9, status="REJECTED", counts=(3, 3, 1, 3)),
        elsewhere,
    ]
    folder = tmp_path / "experiments"
    folder.mkdir()
    for i, row in enumerate(rows):
        (folder / f"{i}.json").write_text(row.model_dump_json())
    assert verified_poles("Qwen/Qwen2.5-0.5B", tmp_path) == {3: {(117, "positive")}}
    assert verified_poles("no/such-model", tmp_path) == {}


def test_verified_poles_read_only_the_model_folder_when_it_exists(tmp_path, record):
    from openinterpretability.coverage import verified_poles
    from tests.test_compiler import experiment

    folder = tmp_path / "experiments" / "Qwen--Qwen2.5-0.5B"
    folder.mkdir(parents=True)
    (folder / "a.json").write_text(
        experiment(record, idx=7, status="VERIFIED", counts=(10, 0, 5, 0)).model_dump_json()
    )
    other = tmp_path / "experiments" / "other--model"
    other.mkdir()
    (other / "bad.json").write_text("not a record")
    assert verified_poles("Qwen/Qwen2.5-0.5B", tmp_path) == {3: {(7, "positive")}}


def test_resample_poles_take_rows_from_the_fit_set_and_keep_the_named_parts():
    rows = torch.tensor([[1.0, -2.0], [-3.0, 4.0]])
    act = torch.tensor([[[5.0, -6.0], [-7.0, 8.0], [9.0, 10.0]]])
    out = resample_poles(rows, set(), 2, seed=3)(act)
    assert out.shape == act.shape
    # With nothing kept, each position is one whole fit row.
    assert all(pos.tolist() in rows.tolist() for pos in out[0])
    kept = resample_poles(rows, {(0, "positive"), (1, "negative")}, 2, seed=3)(act)
    donors = out[0]
    for real, donor, got in zip(act[0], donors, kept[0], strict=True):
        assert got[0] == real[0].clamp(min=0) + donor[0].clamp(max=0)
        assert got[1] == donor[1].clamp(min=0) + real[1].clamp(max=0)


def test_resample_draws_repeat_with_the_seed_and_change_with_it():
    rows = torch.arange(40.0).view(20, 2)
    act = torch.zeros(1, 30, 2)
    a = resample_poles(rows, set(), 2, seed=1)(act)
    assert torch.equal(a, resample_poles(rows, set(), 2, seed=1)(act))
    assert not torch.equal(a, resample_poles(rows, set(), 2, seed=2)(act))
    assert len(set(a[0, :, 0].tolist())) > 1  # each position draws its own row


def test_fit_rows_are_every_position_of_the_layer(toy_runner):
    fit, _ = windows(toy_runner, TEXTS, 4, 16, seed=0)
    rows = fit_rows(toy_runner, fit, 1, batch=3)
    assert rows.shape == (4 * 16, toy_runner.mlp_width(1)) and rows.device.type == "cpu"
    act = toy_runner.layer_activations(fit[:1], [1])[1].float().flatten(0, -2).cpu()
    assert torch.allclose(rows[:16], act)


def test_resample_layer_row_keeps_everything_and_names_its_ablation(toy_runner):
    fit, test = windows(toy_runner, TEXTS, 4, 16, seed=0)
    width = toy_runner.mlp_width(1)
    everything = {(i, p) for i in range(width) for p in ("positive", "negative")}
    clean = mean_loss(toy_runner, test, batch=2)
    row = layer_row(toy_runner, fit, test, 1, everything, clean, 2, 0, ablation="resample")
    assert row["ablation"] == "resample"
    assert row["loss_kept_verified"] == pytest.approx(clean, abs=1e-5)
    assert row["loss_ablated"] != pytest.approx(clean, abs=1e-6)
    some = {(0, "positive")}
    again = layer_row(toy_runner, fit, test, 1, some, clean, 2, 0, draws=1, ablation="resample")
    assert again["loss_ablated"] == row["loss_ablated"]  # one draw of rows per layer and seed
    assert layer_row(toy_runner, fit, test, 1, some, clean, 2, 0)["ablation"] == "mean"
    with pytest.raises(ValueError, match="unknown ablation 'zero'"):
        layer_row(toy_runner, fit, test, 1, some, clean, 2, 0, ablation="zero")


def test_resample_poles_follow_the_activations_device_and_dtype():
    rows = torch.tensor([[1.0, -2.0], [-3.0, 4.0]])
    act = torch.zeros(1, 3, 2, dtype=torch.float16, device="meta")
    for keep in (set(), {(0, "positive"), (1, "negative")}):
        out = resample_poles(rows, keep, 2, seed=0)(act)
        assert out.device.type == "meta" and out.dtype == torch.float16


def test_resample_layer_row_seeds_each_layer_with_seed_plus_layer(toy_runner, monkeypatch):
    import openinterpretability.coverage as cov

    fit, test = windows(toy_runner, TEXTS, 4, 16, seed=0)
    seeds = []
    real = cov.resample_poles

    def spy(rows, keep, width, seed):
        seeds.append(seed)
        return real(rows, keep, width, seed)

    monkeypatch.setattr(cov, "resample_poles", spy)
    layer_row(toy_runner, fit, test, 1, set(), 1.0, 2, 5, ablation="resample")
    assert seeds == [6]


def test_pole_means_separates_positive_and_negative_parts():
    class FakeRunner:
        def layer_activations(self, chunk, layers):
            assert layers == [0]
            return {0: torch.tensor([[[2.0, -4.0], [-1.0, 0.5]]])}

    pos, neg = pole_means(FakeRunner(), torch.zeros((1, 2), dtype=torch.long), layer=0, batch=2)
    assert pos.tolist() == pytest.approx([1.0, 0.25])
    assert neg.tolist() == pytest.approx([-0.5, -2.0])
