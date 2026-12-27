"""The statistics of the mechanism-gate fix study (scripts/mechanism_gate_fix.py, #5240)."""

import importlib.util
import sys
from pathlib import Path

import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "mechanism_gate_fix.py"
spec = importlib.util.spec_from_file_location("mechanism_gate_fix", SCRIPT)
mgf = importlib.util.module_from_spec(spec)
sys.modules["mechanism_gate_fix"] = mgf
spec.loader.exec_module(mgf)


def test_the_share_interval_holds_the_share():
    hits = [True] * 30 + [False] * 70
    low, high = mgf.share_interval(hits)
    assert low < 0.3 < high
    assert mgf.share_interval([False] * 5) == (0.0, 0.0)


def test_the_paired_difference_is_signed_and_its_interval_holds_it():
    a = [True] * 60 + [False] * 40
    b = [True] * 40 + [False] * 60
    d, low, high = mgf.paired_difference(a, b)
    assert d == 0.2
    assert low <= d <= high
    assert mgf.paired_difference(b, a)[0] == -0.2


def test_a_gate_fixes_only_where_it_opens_and_the_corrector_fixes():
    t = torch.tensor
    row = mgf.gate_row("g", t([True, True, False, False]), t([True, False, True, False]),
                       t([True, False]), t([True, True]), t([True, True, False, False]),
                       t([0.4, 0.4, 1.0, 1.0]))  # fmt: skip
    assert row["gate"] == "g" and row["table"] == "gate"
    assert row["opens_wrong"] == 0.5
    assert row["fixed"] == 0.25
    assert row["fixed_low"] <= 0.25 <= row["fixed_high"]
    assert row["opens_right"] == 0.5
    assert row["broken"] == 0.5
    assert row["corpus_open"] == 0.5
    assert row["corpus_kl"] == 0.2  # the KL where it is shut counts as zero


def test_a_gate_with_no_corpus_reading_has_no_corpus_measures():
    t = torch.tensor
    row = mgf.gate_row("m", t([True]), t([True]), t([False]), t([False]), None, t([3.0]))
    assert row["corpus_open"] is None and row["corpus_kl"] is None
    assert row["fixed"] == 1.0


def test_random_gates_are_signed_and_cut_on_both_negative_groups():
    # One feature: the wrong copies are low, so the sign must flip.
    fit_x = torch.tensor([[-3.0], [-2.0]] + [[1.0]] * 20 + [[0.0]] * 20 + [[-1.0]])
    gates = mgf.random_gates(fit_x, 2, 20, [torch.tensor([[-9.0], [9.0]])], count=3)
    assert len(gates) == 3
    for (opened,) in gates:
        assert opened.tolist() == [True, False]


def test_random_gates_differ_between_directions():
    torch.manual_seed(0)
    fit_x = torch.randn(60, 8)
    test = torch.randn(200, 8)
    gates = mgf.random_gates(fit_x, 20, 20, [test], count=5)
    masks = {tuple(g[0].tolist()) for g in gates}
    assert len(masks) > 1


def test_the_null_takes_the_median_and_95th_percentile():
    rows = [{"fixed": v / 100, "broken": 0.0, "corpus_open": v / 10, "corpus_kl": v}
            for v in range(100)]  # fmt: skip
    null = mgf.null_row(rows)
    assert null["directions"] == 100 and null["table"] == "null"
    assert null["fixed_median"] == 0.5
    assert null["fixed_95"] == 0.95
    assert null["corpus_kl_95"] == 95
    assert null["broken_median"] == 0.0


def _measure(attention, cosine, wrong):
    return {"attention": attention, "cosine": cosine, "wrong": wrong}


def test_the_mechanism_gate_opens_on_its_kind_of_prompt():
    fit = [_measure([0.9, 0.8, 0.9], -0.5, True) for _ in range(20)]
    fit += [_measure([0.1, 0.2, 0.1], 0.9, False) for _ in range(20)]
    fit[0] = _measure([0.85, 0.8, 0.9], -0.4, True)  # some spread, so the scaler is finite
    fit[20] = _measure([0.15, 0.2, 0.1], 0.8, False)
    for cols in (4, 3):
        gate = mgf.mechanism_gate(fit, cols)
        test = [_measure([0.9, 0.9, 0.9], -0.5, True), _measure([0.1, 0.1, 0.1], 0.9, False)]
        assert mgf.mechanism_opens(gate, test, cols).tolist() == [True, False]
