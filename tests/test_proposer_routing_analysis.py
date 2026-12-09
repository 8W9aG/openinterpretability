from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from openinterpretability.agents.proposer_line import BROAD_SHARE
from openinterpretability.core.agent_names import canonical_agent
from scripts import proposer_routing_analysis as pra
from scripts import proposer_routing_stats as prs


def _make_record(
    *,
    proposer: str = "external/claude-opus-5-5",
    reviewer: str = "external/claude-sonnet-5-5",
    status: str = "VERIFIED",
    timestamp: str = "2026-11-25T00:00:00Z",
    active_share: float | None = 0.005,
    with_histogram: bool = False,
    target_model: str = "EleutherAI/pythia-70m",
    unit_kind: str = "neuron",
    selection: str = "random",
    supersedes: str | None = None,
    protocol_version: str = "0.10",
    proposer_usd: float | None = 0.40,
    reviewer_usd: float | None = 0.15,
    include_verdict: bool = True,
) -> dict:
    ident: dict = {"model_name": target_model, "layer": 1}
    if unit_kind == "head":
        ident["head_idx"] = 2
    elif unit_kind == "feature":
        ident["feature_idx"] = 7
    else:
        ident["neuron_idx"] = 3
        ident["pole"] = "positive"

    calls = []
    if proposer_usd is not None:
        calls.append({"agent": "proposer", "model": proposer, "cost_usd": proposer_usd})
    if reviewer_usd is not None:
        calls.append({"agent": "reviewer", "model": reviewer, "cost_usd": reviewer_usd})

    sub: dict = {
        "identifier": ident,
        "submitting_agent_model": proposer,
        "supersedes": supersedes,
        "provenance": {
            "selection": selection,
            "costs": {"stages": [], "llm_calls": calls},
        },
    }
    if with_histogram:
        sub["max_activation"] = 4.0
        sub["activation_histogram"] = {
            "bin_edges": [0.0, 1.0, 2.0, 4.0],
            "counts": [90, 5, 5],
        }

    if not include_verdict:
        return {"submission": sub, "verdict": None}

    ver: dict = {
        "status": status,
        "reviewer_agent_model": reviewer,
        "timestamp": timestamp,
        "policy": {"protocol_version": protocol_version, "activation_threshold": 0.25},
        "metrics": {
            "active_share": active_share,
            "specificity": 0.85 if status == "VERIFIED" else 0.50,
            "sensitivity": 0.90 if status == "VERIFIED" else 0.60,
        },
    }
    return {"submission": sub, "verdict": ver}


def _row(
    *,
    unit_slug: str = "m/L0/N0",
    proposer_raw: str = "external/claude-opus-5-5",
    reviewer_raw: str = "external/claude-sonnet-5-5",
    verified: bool = True,
    active_share: float | None = 0.005,
    target_model: str = "EleutherAI/pythia-70m",
    unit_type: str = "neuron",
    selection: str = "random",
    is_revision: bool = False,
    protocol_version: str = "0.10",
    proposer_usd: float | None = 0.40,
    total_usd: float | None = 0.55,
    timestamp: str = "2026-11-25T00:00:00Z",
) -> prs.RecordRow:
    return prs.RecordRow(
        timestamp=timestamp,
        target_model=target_model,
        unit_type=unit_type,
        selection=selection,
        is_revision=is_revision,
        protocol_version=protocol_version,
        unit_slug=unit_slug,
        proposer_raw=proposer_raw,
        proposer=canonical_agent(proposer_raw),
        reviewer_raw=reviewer_raw,
        reviewer=canonical_agent(reviewer_raw),
        verified=verified,
        active_share=active_share,
        specificity=0.8 if verified else 0.4,
        sensitivity=0.9 if verified else 0.6,
        proposer_usd=proposer_usd,
        total_usd=total_usd,
    )


def test_parse_record_and_fallbacks():
    assert prs.parse_record(_make_record(include_verdict=False), "m/L1/N3") is None

    # Histogram fallback when metrics.active_share is None (10/100 tokens >= 0.25 * 4.0 = 1.0).
    row_hist = prs.parse_record(
        _make_record(active_share=None, with_histogram=True, unit_kind="head"),
        "m/L1/H2",
    )
    assert row_hist is not None
    assert row_hist.unit_type == "head"
    assert row_hist.active_share == pytest.approx(0.10)
    assert row_hist.proposer_usd == pytest.approx(0.40)
    assert row_hist.total_usd == pytest.approx(0.55)

    # Missing both active_share and histogram yields None; unpriced call yields None cost.
    raw = _make_record(active_share=None, with_histogram=False, unit_kind="feature")
    raw["submission"]["provenance"]["costs"]["llm_calls"].append(
        {"agent": "proposer", "model": "external/claude-opus-5-5", "cost_usd": None}
    )
    row_none = prs.parse_record(raw, "m/L1/F7")
    assert row_none is not None
    assert row_none.unit_type == "feature"
    assert row_none.active_share is None
    assert row_none.proposer_usd is None
    assert row_none.total_usd is None

    row_no_calls = prs.parse_record(
        _make_record(proposer_usd=None, reviewer_usd=None),
        "m/L1/N3",
    )
    assert row_no_calls is not None and row_no_calls.proposer_usd is None


def test_wilson_and_band_name():
    assert prs.wilson_interval(0, 0) == (0.0, 0.0, 0.0)
    rate0, lo0, hi0 = prs.wilson_interval(0, 10)
    assert rate0 == 0.0 and lo0 == 0.0 and 0.0 < hi0 < 0.35
    rate1, lo1, hi1 = prs.wilson_interval(10, 10)
    assert rate1 == 1.0 and 0.65 < lo1 < 1.0 and hi1 == pytest.approx(1.0)

    assert prs.band_name(None) is None
    assert prs.band_name(0.0) == "<1%"
    assert prs.band_name(0.01) == "1-3%"
    assert prs.band_name(BROAD_SHARE) == "3-10%"
    assert prs.band_name(0.10) == ">=10%"
    assert prs.band_name(-0.01) is None
    assert prs.band_name(1.5) is None


def test_summarize_cell_and_band_table():
    empty = pra.summarize_cell([])
    assert empty["n"] == 0
    assert empty["mean_proposer_usd"] is None
    assert empty["proposer_usd_per_verified"] is None

    # Priced rows with zero verified produce mean cost but None per-VERIFIED cost.
    unverified = [_row(verified=False, proposer_usd=0.10, total_usd=0.20)]
    cell_zero = pra.summarize_cell(unverified)
    assert cell_zero["verified"] == 0
    assert cell_zero["mean_proposer_usd"] == pytest.approx(0.10)
    assert cell_zero["proposer_usd_per_verified"] is None
    assert cell_zero["total_usd_per_verified"] is None

    # Mixed priced/unpriced and canonical grouping.
    rows = [
        _row(
            proposer_raw="external/deepseek-flash",
            verified=True,
            active_share=0.005,
            proposer_usd=0.08,
            total_usd=0.20,
        ),
        _row(
            proposer_raw="deepseek/deepseek-flash",
            verified=False,
            active_share=0.02,
            proposer_usd=None,
            total_usd=None,
        ),
        _row(proposer_raw="external/deepseek-flash", verified=True, active_share=None),
        _row(proposer_raw="other/model", verified=True, active_share=0.005),
    ]
    raw_tbl = pra.band_table(rows, ("external/deepseek-flash",), use_canonical=False)
    assert raw_tbl["overall"]["external/deepseek-flash"]["n"] == 1
    assert raw_tbl["by_band"]["<1%"]["external/deepseek-flash"][
        "proposer_usd_per_verified"
    ] == pytest.approx(0.08)

    canon_tbl = pra.band_table(rows, ("deepseek-flash",), use_canonical=True)
    assert canon_tbl["overall"]["deepseek-flash"]["n"] == 2
    assert canon_tbl["by_band"]["1-3%"]["deepseek-flash"]["n"] == 1


def test_bootstrap_gap_and_did():
    # Empty and zero-draw edge cases.
    assert prs.bootstrap_gap([], [], draws=0)["diff"] == 0.0
    assert prs.bootstrap_did([], [], [], [], draws=0)["p_value"] == 1.0

    # Zero-rate and all-verified edge cases for risk/odds ratios.
    all_yes = [_row(unit_slug=f"u{i}", verified=True) for i in range(4)]
    all_no = [_row(unit_slug=f"v{i}", verified=False) for i in range(4)]
    g_zero = prs.bootstrap_gap(all_yes, all_no, draws=50, seed=1)
    assert g_zero["diff"] == pytest.approx(1.0)
    assert g_zero["risk_ratio"] is None
    assert g_zero["odds_ratio"] is None

    # Interior rates produce finite risk and odds ratios.
    mix_a = [_row(unit_slug=f"a{i}", verified=i < 3) for i in range(4)]
    mix_b = [_row(unit_slug=f"b{i}", verified=i < 1) for i in range(4)]
    g_mid = prs.bootstrap_gap(mix_a, mix_b, draws=100, seed=2)
    assert g_mid["risk_ratio"] == pytest.approx(3.0)
    assert g_mid["odds_ratio"] == pytest.approx(9.0)
    assert g_mid["ci_low"] <= g_mid["diff"] <= g_mid["ci_high"]

    # Broad gap (0.0) minus narrow gap (+0.5) gives negative DiD (-0.5).
    broad_eq = [_row(unit_slug=f"be{i}", verified=i < 1) for i in range(4)]
    did = prs.bootstrap_did(broad_eq, broad_eq, mix_a, mix_b, draws=200, seed=3)
    assert did["did"] == pytest.approx(-0.5)
    assert did["ci_low"] <= did["did"] <= did["ci_high"]
    assert 0.0 <= did["p_value"] <= 1.0


def test_fit_logistic_and_interaction():
    # Small sample returns None coefficients.
    small = [_row(proposer_raw="a"), _row(proposer_raw="b")]
    assert prs.logistic_interaction(small, "a", "b")["beta_interaction"] is None

    # Exercise max_iter exit without early break.
    x = np.array([[1.0, -1.0], [1.0, 1.0]])
    y = np.array([0.0, 1.0])
    beta1, se1 = prs.fit_logistic(x, y, max_iter=1)
    assert beta1.shape == (2,) and se1.shape == (2,)

    # Construct synthetic dataset where stronger model leads on narrow units but not broad units.
    rows: list[prs.RecordRow] = []
    for i in range(20):
        # Narrow: stronger 16/20, cheaper 6/20
        rows.append(
            _row(
                unit_slug=f"ns{i}",
                proposer_raw="strong",
                verified=i < 16,
                active_share=0.002,
                target_model="m1" if i % 2 == 0 else "m2",
                unit_type="neuron" if i % 3 else "head",
                selection="random" if i % 2 == 0 else "manual",
                is_revision=i % 4 == 0,
                protocol_version="0.10" if i % 2 == 0 else "0.11",
            )
        )
        rows.append(
            _row(
                unit_slug=f"nc{i}",
                proposer_raw="cheap",
                verified=i < 6,
                active_share=0.002,
                target_model="m1" if i % 2 == 0 else "m2",
                unit_type="neuron" if i % 3 else "head",
                selection="random" if i % 2 == 0 else "manual",
                is_revision=False,
                protocol_version="0.10",
            )
        )
        # Broad: stronger 5/20, cheaper 5/20
        rows.append(
            _row(
                unit_slug=f"bs{i}",
                proposer_raw="strong",
                verified=i < 5,
                active_share=0.20,
                target_model="m1" if i % 2 == 0 else "m2",
                unit_type="neuron",
                selection="random",
                is_revision=False,
                protocol_version="0.10",
            )
        )
        rows.append(
            _row(
                unit_slug=f"bc{i}",
                proposer_raw="cheap",
                verified=i < 5,
                active_share=0.20,
                target_model="m1" if i % 2 == 0 else "m2",
                unit_type="neuron",
                selection="random",
                is_revision=False,
                protocol_version="0.10",
            )
        )
    unadj = prs.logistic_interaction(rows, "strong", "cheap", adjusted=False)
    adj = prs.logistic_interaction(rows, "strong", "cheap", adjusted=True)
    assert unadj["n"] == 80
    assert unadj["beta_interaction"] < -0.5
    assert unadj["p_value"] < 0.05
    assert adj["beta_interaction"] < -0.5

    # Adjusted regression when is_revision is constant (all False) skips revision column cleanly.
    no_rev = [
        _row(
            proposer_raw=r.proposer_raw,
            verified=r.verified,
            active_share=r.active_share,
            is_revision=False,
        )
        for r in rows
    ]
    adj_const = prs.logistic_interaction(no_rev, "strong", "cheap", adjusted=True)
    assert adj_const["beta_interaction"] < -0.5


def test_paired_units_and_routing_costs():
    opus, ds, muse = pra.PRIMARY_PROPOSERS
    # Populate all four bands for all three proposers, plus paired units.
    band_shares = [0.005, 0.02, 0.05, 0.15]
    rows: list[prs.RecordRow] = []
    for idx, share in enumerate(band_shares):
        # Opus verifies 2/2 in <1%, 1/2 in >=1%; DS 1/2 in all; Muse 0/2 in <1%, 1/2 in >=1%.
        for k in range(2):
            slug = f"m/L{idx}/N{k}"
            rows.append(
                _row(
                    unit_slug=slug,
                    proposer_raw=opus,
                    verified=(k < 2 if idx == 0 else k < 1),
                    active_share=share,
                    proposer_usd=0.40,
                    total_usd=0.55,
                )
            )
            rows.append(
                _row(
                    unit_slug=slug,
                    proposer_raw=ds,
                    verified=(k < 1),
                    active_share=share,
                    proposer_usd=0.07,
                    total_usd=0.20,
                )
            )
            rows.append(
                _row(
                    unit_slug=slug,
                    proposer_raw=muse,
                    verified=(k < 1 if idx > 0 else False),
                    active_share=share,
                    proposer_usd=0.01,
                    total_usd=0.10,
                )
            )
    # Add an unpaired unit and a row without active_share to test skipping branches.
    rows.append(_row(unit_slug="m/L9/N9", proposer_raw=opus, verified=True, active_share=0.005))
    rows.append(_row(unit_slug="m/L9/N8", proposer_raw=opus, verified=True, active_share=None))

    paired = pra.paired_units_summary(rows)
    pair_key = f"{opus} vs {ds}"
    assert paired[pair_key]["<1%"]["units"] == 2
    assert paired[pair_key]["<1%"]["stronger_rate"] == 1.0
    assert paired[pair_key]["<1%"]["cheaper_rate"] == 0.5

    tbl = pra.band_table(rows, pra.PRIMARY_PROPOSERS)
    rc = pra.routing_costs(rows, tbl)
    assert sum(rc["band_weights"].values()) == pytest.approx(1.0, abs=1e-4)
    # At <1%: Opus 1.0 ($0.40), DS 0.5 ($0.07) -> breakeven = (0.5*0.40 - 0.07)/0.5 = 0.26.
    assert rc["breakeven_overhead_under_1pct_opus_vs_deepseek"] == pytest.approx(0.26)
    prop_only = rc["scenarios"]["proposer_only"]
    assert (
        prop_only["uniform_deepseek"]["usd_per_verified"]
        < prop_only["uniform_opus"]["usd_per_verified"]
    )

    # Zero-verified policy produces usd_per_verified = None.
    zero_rows = [
        _row(proposer_raw=p, verified=False, active_share=s, proposer_usd=0.05)
        for p in pra.PRIMARY_PROPOSERS
        for s in band_shares
    ]
    zero_tbl = pra.band_table(zero_rows, pra.PRIMARY_PROPOSERS)
    zero_rc = pra.routing_costs(zero_rows, zero_tbl)
    assert zero_rc["scenarios"]["proposer_only"]["uniform_opus"]["usd_per_verified"] is None
    assert zero_rc["breakeven_overhead_under_1pct_opus_vs_deepseek"] is None


def test_load_rows_analyze_and_cli(tmp_path: Path):
    assert prs.load_rows(tmp_path / "missing") == []
    exp = tmp_path / "experiments" / "EleutherAI--pythia-70m" / "L1" / "N3-positive"
    exp.mkdir(parents=True)
    (exp / "20261125T000000Z.json").write_text(
        json.dumps(
            _make_record(proposer="external/deepseek-flash", status="VERIFIED", active_share=0.005)
        ),
        encoding="utf-8",
    )
    (exp / "20261110T000000Z.json").write_text(
        json.dumps(
            _make_record(
                proposer="external/claude-opus-5-5",
                status="REJECTED",
                timestamp="2026-11-10T00:00:00Z",
                active_share=0.15,
            )
        ),
        encoding="utf-8",
    )
    (exp / "20261126T000000Z.json").write_text(
        json.dumps(_make_record(include_verdict=False)),
        encoding="utf-8",
    )

    loaded = prs.load_rows(tmp_path)
    assert len(loaded) == 2

    out_file = tmp_path / "out" / "report.json"
    runner = CliRunner()
    res_file = runner.invoke(
        pra.main,
        [
            "--wiki-dir",
            str(tmp_path),
            "--since",
            "2026-11-20",
            "--draws",
            "20",
            "--out",
            str(out_file),
        ],
    )
    assert res_file.exit_code == 0
    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["total_records"] == 2
    assert data["recent_records"] == 1

    res_stdout = runner.invoke(
        pra.main,
        ["--wiki-dir", str(tmp_path), "--since", "2026-11-20", "--draws", "20"],
    )
    assert res_stdout.exit_code == 0
    assert json.loads(res_stdout.output)["primary_recent_records"] == 1
