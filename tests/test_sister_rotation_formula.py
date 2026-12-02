"""Tests for scripts/sister_rotation_formula.py: the rotated reference and its formula (#4018)."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "sister_rotation_formula", ROOT / "scripts" / "sister_rotation_formula.py"
)
assert spec and spec.loader
srf = importlib.util.module_from_spec(spec)
sys.modules["sister_rotation_formula"] = srf
spec.loader.exec_module(srf)


def test_a_pole_equal_to_a_rotated_pole_has_reference_one():
    torch.manual_seed(0)
    a = torch.randn(500, 4)
    turn = torch.eye(4)
    x = a[:, 2].clamp(min=0)[:, None]  # the positive pole of unit 2
    sums = srf.Sums(1, 4)
    sums.add(x[:250], a[:250], turn)
    sums.add(x[250:], a[250:], turn)
    found = sums.result()[0]
    assert found["exact"] == 1.0
    assert math.isclose(found["trace"], float(a.var(0, unbiased=False).sum()), rel_tol=1e-6)
    cov = (x[:, 0] - x.mean()) @ (a - a.mean(0)) / 500
    assert math.isclose(found["c_norm"], float(cov.norm()), rel_tol=1e-6)


def test_a_constant_pole_has_no_formula_reference():
    assert srf.formula(0.0, 0.0, 3.0, 3.6) == 0.0


def test_the_formula_grows_with_the_covariance_and_the_width():
    small, large = srf.formula(1.0, 1.0, 4.0, 3.0), srf.formula(2.0, 1.0, 4.0, 3.0)
    assert large == 2 * small
    assert srf.max_abs_normal(3000, draws=200) > srf.max_abs_normal(30, draws=200)


def test_units_read_the_slug_and_the_top_match_layer():
    rows = [{"slug": "org--m/L3/N17-negative", "matches": [{"layer": 5}, {"layer": 1}]}]
    assert srf._units(rows) == [(3, 17, "negative", 5)]
