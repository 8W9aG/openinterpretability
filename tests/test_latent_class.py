"""Tests of scripts/latent_class.py (issue #9057)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import latent_class as lc  # noqa: E402


def simulate(rng, n_each=2000, se=(0.8, 0.7, 0.6), sp=(0.9, 0.85, 0.95)):
    """Units of four populations with known prevalence and independent tests."""
    prev = [0.7, 0.5, 0.1, 0.2]
    pop = np.repeat(np.arange(4), n_each)
    truth = rng.random(pop.size) < np.array(prev)[pop]
    tests = {}
    for name, a, b in zip(("probe", "simulation", "steering"), se, sp, strict=True):
        tests[name] = np.where(truth, rng.random(pop.size) < a, rng.random(pop.size) > b)
        tests[name] = tests[name].astype(int)
    return tests, pop, prev


def test_fit_recovers_known_rates():
    tests, pop, prev = simulate(np.random.default_rng(1))
    groups = [["probe"], ["simulation"], ["steering"]]
    fitted = lc.fit(lc.joint_cells(tests, groups), pop, [2, 2, 2], np.random.default_rng(2))
    out = lc.rates(fitted, groups)
    assert out["tests"]["probe"]["sensitivity"] == pytest.approx(0.8, abs=0.04)
    assert out["tests"]["simulation"]["specificity"] == pytest.approx(0.85, abs=0.04)
    assert list(out["prevalence"].values()) == pytest.approx(prev, abs=0.04)


def test_joined_group_gives_marginal_rates():
    tests, pop, _ = simulate(np.random.default_rng(3))
    groups = [["probe"], ["simulation", "steering"]]
    fitted = lc.fit(lc.joint_cells(tests, groups), pop, [2, 4], np.random.default_rng(4))
    out = lc.rates(fitted, groups)
    assert out["tests"]["steering"]["sensitivity"] == pytest.approx(0.6, abs=0.06)
    assert out["tests"]["simulation"]["specificity"] == pytest.approx(0.85, abs=0.06)


def test_joint_cells_reads_group_as_binary_number():
    tests = {"a": np.array([0, 1, 0, 1]), "b": np.array([0, 0, 1, 1])}
    assert lc.joint_cells(tests, [["a", "b"], ["b"]]).tolist() == [[0, 0], [1, 0], [2, 1], [3, 1]]


def row(arm="trained", half="early", **values):
    """One joint-table row with the fields that the tests read."""
    v = {"simulation": 0.7, "steering": 0.2, "transfer": 0.7, "own_embedding": 0.7,
         "transfer_embedding": 0.7, "verified": True, **values}  # fmt: skip
    return {
        "arm": arm, "layer_half": half, "probe": {"verified": v["verified"]},
        "simulation": {"window_auroc": v["simulation"]},
        "steering": {"lift_over_control": v["steering"]},
        "own_score": {"embedding_auroc": v["own_embedding"]},
        "sister_transfer": {"detection_ba": v["transfer"],
                            "embedding_auroc": v["transfer_embedding"]},
    }  # fmt: skip


def test_binary_tests_cut_at_threshold_and_missing_is_negative():
    rows = [row(simulation=0.6), row(simulation=0.59), row(simulation=None), row(verified=False)]
    tests = lc.binary_tests(rows, lc.THRESHOLDS)
    assert tests["simulation"].tolist() == [1, 0, 0, 1]
    assert tests["probe"].tolist() == [1, 1, 1, 0]


def test_populations_index_arm_and_half():
    rows = [row("trained", "late"), row("untrained", "early")]
    assert lc.populations(rows).tolist() == [1, 2]


def test_p2_comparison_flags_below_null_and_interval():
    spec = {"tests": {"probe": {"specificity": {"estimate": 0.7, "interval": [0.6, 0.8]}}}}
    out = lc.p2_comparison(spec)
    assert out["below_null"] and out["interval_excludes_null"]
    spec["tests"]["probe"]["specificity"] = {"estimate": 0.85, "interval": [0.7, 0.95]}
    out = lc.p2_comparison(spec)
    assert out["below_null"] and not out["interval_excludes_null"]
    spec["tests"]["probe"]["specificity"] = {"estimate": 0.95, "interval": [0.9, 1.0]}
    assert not lc.p2_comparison(spec)["below_null"]


def test_analyse_runs_on_stored_table_shape():
    rng = np.random.default_rng(5)
    rows = [row(arm=a, half=h, verified=bool(rng.random() < 0.4),
                simulation=float(rng.random()), steering=float(rng.random() / 4),
                transfer=float(rng.random()), own_embedding=float(rng.random()),
                transfer_embedding=float(rng.random()))
            for a in ("trained", "untrained")
            for h in ("early", "late")
            for _ in range(40)]  # fmt: skip
    out = lc.analyse(rows, bootstraps=3)
    assert out["units"] == 160 and set(out["specs"]) == set(lc.SPECS)
    probe = out["specs"]["independent"]["tests"]["probe"]
    assert 0 <= probe["specificity"]["estimate"] <= 1


def test_stored_table_has_the_populations_of_the_page():
    rows = lc.load()
    pop = lc.populations(rows)
    assert np.bincount(pop).tolist() == [78, 82, 18, 22]


def test_to_text_is_valid_json_with_one_line_per_spec():
    import json

    out = {"units": 2, "specs": {"a": {"x": 1}, "b": {"x": 2}}}
    text = lc.to_text(out)
    assert json.loads(text) == out
    assert len(text.splitlines()) == 7


def test_cli_prints_json_with_threshold_sensitivity(tmp_path):
    import json

    from click.testing import CliRunner

    rng = np.random.default_rng(6)
    rows = [
        row(arm=a, half=h, verified=bool(rng.random() < 0.5), simulation=float(rng.random()))
        for a in ("trained", "untrained")
        for h in ("early", "late")
        for _ in range(30)
    ]
    table = tmp_path / "table.jsonl"
    table.write_text("\n".join(json.dumps(r) for r in rows))
    result = CliRunner().invoke(
        lc.main, ["--table", str(table), "--bootstraps", "5", "--sensitivity"]
    )
    assert result.exit_code == 0
    out = json.loads(result.output)
    assert out["units"] == 120 and set(out["threshold_sensitivity"]) == {"-0.05", "+0.05"}
