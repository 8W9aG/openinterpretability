"""``scripts/development_drift.py``: schedule and drift analysis (#16473)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import development_drift as drift  # noqa: E402


def test_pythia_schedule_has_the_configured_endpoints():
    assert drift.pythia_lr(0) == 0.0
    assert drift.pythia_lr(1430) == pytest.approx(0.001)
    assert drift.pythia_lr(143000) == pytest.approx(0.0001)
    assert drift.pythia_lr(143000) < drift.pythia_lr(128000) < drift.pythia_lr(64000)
    assert drift.pythia_lr(-5) == 0.0


def test_pythia_integral_is_the_sum_between_steps():
    assert drift.pythia_lr_sum(0, 0) == 0.0
    assert drift.pythia_lr_sum(100, 200) == pytest.approx(
        sum(drift.pythia_lr(s) for s in range(101, 201))
    )
    total = drift.pythia_lr_sum(0, 143000)
    assert total > 50 and drift.pythia_lr_sum(0, 16000) < total


def test_olmo_schedules_and_steps():
    assert drift.olmo_step("stage1-step16000-tokens336B") == ("stage1", 16000)
    assert drift.olmo_step("stage2-ingredient3-step23852-tokens51B") == ("stage2", 23852)
    assert drift.olmo_stage1_lr(0) == 0.0
    assert drift.olmo_stage1_lr(4000) == pytest.approx(4.0e-4)
    assert drift.olmo_stage1_lr(1907359) < 4.0e-4
    assert drift.olmo_stage2_lr(0) == drift.OLMO_STAGE2_LR
    assert drift.olmo_stage2_lr(23852) == 0.0
    assert drift.olmo_lr("stage2-ingredient3-step23852-tokens51B") == (0.0, "stage2")
    assert drift.olmo_lr_sum("stage1-step16000-tokens336B",
                             "stage1-step32000-tokens672B") > 0  # fmt: skip
    assert drift.olmo_lr_sum("stage1-step1907359-tokens4001B",
                             "stage2-ingredient3-step23852-tokens51B") > 0  # fmt: skip


def test_ranks_average_ties_and_spearman_is_symmetric():
    assert drift._ranks([10.0, 20.0, 20.0, 30.0]) == [1.0, 2.5, 2.5, 4.0]
    assert drift.spearman([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert drift.spearman([1, 2, 3], [6, 4, 2]) == pytest.approx(-1.0)
    assert drift.spearman([1, 1, 1], [1, 2, 3]) is None
    assert drift.spearman([1], [1]) is None


def test_spearman_p_values():
    assert drift.spearman_p(1.0, 10) == 0.0
    assert drift.spearman_p(None, 10) is None and drift.spearman_p(0.5, 2) is None
    assert 0.0 < drift.spearman_p(0.5, 10) < 1.0


def test_correlation_row_drops_missing_pairs():
    row = drift.correlation_row("n", "s", [1, 2, None, 3], [1, 4, 5, 2])
    assert row["n"] == 3 and row["rho"] is not None and row["table"] == "correlation"
    empty = drift.correlation_row("n", "s", [None], [1])
    assert empty["n"] == 0 and empty["rho"] is None and empty["p"] is None


def test_positive_and_pole_key():
    assert drift.positive("m/L0/N1-positive") and not drift.positive("m/L0/N1-negative")
    assert drift.pole_key("m/L4/N780-positive") == (4, 780)


def test_sva_index_reads_circuit_and_top_rank():
    rows = [{"table": "checkpoint", "step": 10, "k50": 2, "accuracy": 0.9, "full": 3.0,
             "necessity": 0.5, "neurons": [[0, 780], [1, 419]],
             "top_neurons": [[0, 780, 2.9]]}]  # fmt: skip
    index = drift.sva_index(rows)
    assert index[10]["k50"] == 2 and index[10]["neurons"] == {(0, 780), (1, 419)}
    assert index[10]["top"][(0, 780)] == (1, 2.9)
    assert drift.sva_index([{"table": "meta"}]) == {}


def test_build_step_rows_and_analyse_handle_clean_and_missing_values():
    pole_rows = [
        {
            "table": "pole",
            "slug": "m/L0/N1-positive",
            "step": 16000,
            "r_final": 1.0,
            "r_prev": 0.9,
            "holds": True,
            "specificity": 0.9,
            "sensitivity": 0.9,
        },
        {
            "table": "pole",
            "slug": "m/L0/N1-positive",
            "step": 32000,
            "r_final": 1.0,
            "r_prev": 0.8,
            "holds": True,
            "specificity": 0.9,
            "sensitivity": 0.9,
        },
        {
            "table": "pole",
            "slug": "m/L0/N2-positive",
            "step": 16000,
            "r_final": 1.0,
            "r_prev": float("nan"),
            "holds": True,
            "specificity": 0.9,
            "sensitivity": 0.9,
        },
        {
            "table": "pole",
            "slug": "m/L0/N2-positive",
            "step": 32000,
            "r_final": 1.0,
            "r_prev": 0.9,
            "holds": False,
            "specificity": 0.7,
            "sensitivity": 0.9,
        },
        {"table": "loss", "step": 16000, "loss": 3.6},
        {"table": "loss", "step": 32000, "loss": 3.5},
    ]
    tail_rows = [
        {
            "table": "tail",
            "slug": "m/L0/N1-positive",
            "step": 16000,
            "tail_loss_final_top": 3.7,
            "tail_loss_final_active": 3.7,
            "tail_loss_own_top": 3.7,
            "active_share": 0.04,
            "max": 1.0,
            "threshold": 0.25,
            "tokens": 10,
        },
        {
            "table": "tail",
            "slug": "m/L0/N1-positive",
            "step": 32000,
            "tail_loss_final_top": 3.6,
            "tail_loss_final_active": 3.6,
            "tail_loss_own_top": 3.6,
            "active_share": 0.03,
            "max": 1.0,
            "threshold": 0.25,
            "tokens": 10,
        },
        {
            "table": "tail",
            "slug": "m/L0/N2-positive",
            "step": 16000,
            "tail_loss_final_top": 3.7,
            "tail_loss_final_active": 3.7,
            "tail_loss_own_top": 3.7,
            "active_share": 0.04,
            "max": 1.0,
            "threshold": 0.25,
            "tokens": 10,
        },
        {
            "table": "tail",
            "slug": "m/L0/N2-positive",
            "step": 32000,
            "tail_loss_final_top": 3.8,
            "tail_loss_final_active": 3.8,
            "tail_loss_own_top": 3.8,
            "active_share": 0.05,
            "max": 1.0,
            "threshold": 0.25,
            "tokens": 10,
        },
    ]
    sva = {16000: {"k50": 4, "accuracy": 0.9, "gap": 3.0, "necessity": 0.5,
                   "neurons": {(0, 1)}, "top": {(0, 1): (1, 2.0)}},
           32000: {"k50": 2, "accuracy": 0.95, "gap": 3.2, "necessity": 0.5,
                   "neurons": {(0, 1)}, "top": {(0, 1): (1, 2.1)}}}  # fmt: skip
    benches = {
        16000: {"lambada-openai": 0.2, "arc-easy": 0.3},
        32000: {"lambada-openai": 0.21, "arc-easy": 0.31},
    }
    steps, poles = drift.build_step_rows(
        "pythia-main",
        "m",
        pole_rows,
        tail_rows,
        sva,
        benches,
        [16000, 32000],
        "pythia",
    )
    assert len(steps) == 2 and len(poles) == 4
    first = next(r for r in poles if r["step"] == 32000 and r["slug"].endswith("N2-positive"))
    assert first["movement"] == pytest.approx(0.1)
    assert steps[0]["movement_median"] == pytest.approx(0.1)  # NaN row left out
    assert steps[0]["failure_rate"] == 0.0 and steps[1]["failure_rate"] == 0.5
    assert steps[1]["tail_top_drop_median"] == pytest.approx(0.0)
    assert steps[1]["active_share_gain_median"] == pytest.approx(0.0)
    assert steps[1]["lambada_delta"] == pytest.approx(0.01)
    assert steps[1]["sva_k50_delta"] == -2
    corrs, summaries = drift.analyse(steps, poles)
    names = {r["name"] for r in corrs}
    assert "movement_vs_tail_drop" in names
    assert any(r["name"] == "pythia-main_sva_k50_final" for r in summaries)
    assert any(r["name"] == "sva_final_k50_poles" for r in summaries)


def test_build_step_rows_olmo_schedule():
    pole_rows = [
        {
            "table": "pole",
            "slug": "m/L0/N1-positive",
            "step": 10000,
            "r_final": 1.0,
            "r_prev": 0.5,
            "holds": True,
            "specificity": 0.9,
            "sensitivity": 0.9,
        },
        {
            "table": "pole",
            "slug": "m/L0/N1-positive",
            "step": 20000,
            "r_final": 1.0,
            "r_prev": 0.4,
            "holds": True,
            "specificity": 0.9,
            "sensitivity": 0.9,
        },
        {"table": "loss", "step": 10000, "loss": 3.6, "revision": "stage1-step10000-tokens21B"},
        {"table": "loss", "step": 20000, "loss": 3.5, "revision": "stage1-step20000-tokens42B"},
    ]
    steps, _ = drift.build_step_rows("olmo2", "m", pole_rows, [], {}, {}, [10000, 20000], "olmo")
    assert steps[0]["lr"] == pytest.approx(4.0e-4, rel=1e-4)
    assert steps[1]["lr_sum_prev"] is not None and steps[1]["lr_cumulative"] > 0


def test_clean_and_rows_of(tmp_path):
    assert drift.clean(None) is None and drift.clean(float("nan")) is None
    assert drift.clean(3) == 3 and drift.clean(2.5) == 2.5
    path = tmp_path / "r.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n')
    assert drift.rows_of(path) == [{"a": 1}, {"a": 2}]
