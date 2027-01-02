"""The figures and the spectrum row of papers/spectral-cut-narrow, on made-up results (#16312)."""

import re
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import figures_spectral_cut_narrow as figures  # noqa: E402
import spectral_cut_narrow as narrow  # noqa: E402
import spectral_cut_narrow_spectrum as spectrum  # noqa: E402


def stats_rows():
    """Two training seeds of every edit. Each value differs between the seeds."""
    return [
        {"table": "condition_stats", "seed": seed, "condition": edit.name, "of": 100,
         "keeps": 80 + i % 10 + 2 * seed, "sst2_share": 0.85 + 0.02 * seed,
         "kl_from_base": 0.01 * (i + 1) + 0.02 * seed, "recovered": i + 2 * seed,
         "newly_broken": 1 + 2 * seed}
        for seed in (0, 1)
        for i, edit in enumerate(narrow.plan())
    ]  # fmt: skip


def change():
    """A change with two strong directions over small noise."""
    generator = torch.Generator().manual_seed(0)
    noise = 0.01 * torch.randn(64, 40, generator=generator)
    noise[0, 0] += 5
    noise[1, 1] += 3
    return noise


def test_averages_pool_the_seeds_and_the_random_draws():
    edits = figures.averages(stats_rows())
    assert "random_matched:0" not in edits
    assert len(edits) == len(narrow.plan()) - 2
    assert edits["dg_hard"]["keep"] == pytest.approx(82)  # 81 and 83
    assert edits["dg_hard"]["sst2"] == pytest.approx(86)
    assert edits["random_matched"]["recovered"] == pytest.approx(6)  # draws 4, 5, 6, plus 1


def test_the_wise_ft_line_ends_at_the_fine_tune_and_the_thresholds_pass_dg_hard():
    kls = {"fine_tune": 9, "wise_ft:0.5": 2, "dg_hard": 5, "threshold:4": 3}
    edits = {name: {"kl": kl} for name, kl in kls.items()}
    assert [v["kl"] for v in figures._curve(edits, "wise_ft")] == [2, 9]
    assert [v["kl"] for v in figures._curve(edits, "threshold")] == [3, 5]


def test_spectrum_row_holds_both_estimators():
    row = spectrum.spectrum_row(change(), "m", 3)
    assert (row["seed"], row["shape"], row["kept_hard"]) == (3, [64, 40], 2)
    assert len(row["values"]) == len(row["shrunk"]) == 40
    assert row["values"][1] > row["threshold"] > row["values"][2]
    assert 0 < row["shrunk"][0] < row["values"][0]
    assert row["shrunk"][-1] == 0


def test_every_kind_of_edit_has_its_own_mark():
    kinds = {figures.kind_of(edit.name) for edit in narrow.plan()}
    assert kinds == set(figures.STYLES) == {k for stage in figures.STAGES for k in stage}
    marks = [style[:2] for style in figures.STYLES.values()]
    assert len(set(marks)) == len(marks)


def test_build_draws_three_figures_and_one_moves():
    drawn = figures.build(stats_rows(), [spectrum.spectrum_row(change(), "m", 0)])
    assert set(drawn) == {"tradeoff.svg", "recovered.svg", "spectrum.svg"}
    text = {name: figure.render() for name, figure in drawn.items()}
    assert "@keyframes" in text["tradeoff.svg"]
    assert not any("nan" in re.sub(r"<style>.*?</style>", "", t, flags=re.S)
                   for t in text.values())  # fmt: skip
    assert "keeps 2 of 40" in text["spectrum.svg"]
    for _, label in figures.BARS:
        assert label in text["recovered.svg"]


def test_energy_rows_give_the_mean_and_the_pooled_share():
    small = torch.tensor([2.0, 1.0, 1.0, 1.0, 1.0])  # energy 8, of which the first holds half
    large = torch.tensor([6.0] + [0.0] * 4)  # energy 36, all of it in the first direction
    rows = {r["condition"]: r for r in spectrum.energy_rows([(small, 5, 5), (large, 5, 5)], 2)}
    assert "wise_ft:0.5" not in rows and "random_matched:0" not in rows
    top, rest = rows["energy:0.15"], rows["energy_rest:0.15"]
    assert top["seed"] == 2 and top["matrices"] == 2
    assert top["directions_mean"] == top["directions_pooled"] == 0.2
    assert top["energy_mean"] == 0.75
    assert top["energy_pooled"] == round(40 / 44, 4)
    assert rest["energy_mean"] == 0.25
    assert rest["energy_pooled"] == round(4 / 44, 4)
