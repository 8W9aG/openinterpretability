"""The formula's reference for the sister search (#8284)."""

import math

import pytest
import torch

from openinterpretability.harness.readouts import sister_reference as ref


def test_max_abs_normal_is_seeded_and_grows_with_width():
    assert ref.max_abs_normal(50) == ref.max_abs_normal(50)
    assert ref.max_abs_normal(50, draws=600, seed=1) != ref.max_abs_normal(50, draws=600, seed=2)
    # The expected maximum of w absolute normals is below sqrt(2 ln 2w), and near it.
    assert 3.3 < ref.max_abs_normal(1000) < math.sqrt(2 * math.log(2000))
    assert ref.max_abs_normal(1000) > ref.max_abs_normal(10) > ref.max_abs_normal(1)
    # draws that are not a multiple of the 500-draw chunk still average every draw.
    assert 0.5 < ref.max_abs_normal(1, draws=501) < 1.1


def test_estimate_scales_caps_and_guards_zero_variance():
    k = ref.KAPPA
    assert ref.estimate(0.2, 1.0, 4.0, 3.0) == pytest.approx(k * 3.0 * 0.2 / 2.0)
    assert ref.estimate(1.0, 4.0, 1.0, 1.0) == pytest.approx(k / 2)
    assert ref.estimate(100.0, 1.0, 1.0, 1.0) == 1.0
    assert ref.estimate(1.0, 0.0, 1.0, 1.0) == 0.0
    assert ref.estimate(1.0, -1.0, 1.0, 1.0) == 0.0


def test_covariance_sums_match_the_formula_over_batches():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(300, 6, generator=g) * torch.tensor([1.0, 2, 3, 4, 5, 6]) + 7
    x = torch.stack([a[:, 0] * 2 + torch.randn(300, generator=g), torch.randn(300, generator=g)], 1)
    sums = ref.CovarianceSums(2)
    assert sums.estimates() == [0.0, 0.0]  # before any batch
    for part in range(0, 300, 70):  # uneven batches give the same totals as one
        sums.add(x[part : part + 70], a[part : part + 70])
    assert sums.n == 300
    xd, ad = x.double(), a.double()
    xc, ac = xd - xd.mean(0), ad - ad.mean(0)
    cov, var_x, trace = xc.T @ ac / 300, (xc**2).mean(0), float((ac**2).mean(0).sum())
    m_w = ref.max_abs_normal(6)
    want = [ref.estimate(float(cov[i].norm()), float(var_x[i]), trace, m_w) for i in range(2)]
    assert sums.estimates() == pytest.approx(want, rel=1e-5)  # float32 batch sums
    assert sums.estimates()[0] > sums.estimates()[1]  # the correlated pole has the higher one


def test_covariance_sums_give_zero_for_a_constant_pole_and_keep_float64():
    sums = ref.CovarianceSums(1)
    sums.add(torch.zeros(0, 1), torch.zeros(0, 3))  # an empty batch counts no position
    assert sums.estimates() == [0.0]
    a = torch.randn(10, 3)
    sums.add(torch.ones(10, 1, dtype=torch.float16), a)
    assert sums.estimates() == [0.0]
    assert {t.dtype for t in (sums.sx, sums.sxx, sums.sa, sums.saa, sums.sxa)} == {torch.float64}
    assert sums.sxa.device.type == "cpu" and sums.sxa.shape == (1, 3)


def test_the_estimate_is_near_a_real_rotation_on_gaussian_data():
    # A pole of a correlated unit, against a random rotation of a w-unit layer. The formula
    # gives the best correlation of the pole with a rectified unit of the rotated layer.
    g = torch.Generator().manual_seed(3)
    n, w = 20000, 64
    a = torch.randn(n, w, generator=g)
    x = (a[:, 0] + a[:, 1] + torch.randn(n, generator=g)).relu()[:, None]
    q, _ = torch.linalg.qr(torch.randn(w, w, generator=g))
    turned = torch.cat([(a @ q).relu(), (-(a @ q)).relu()], 1)
    real = float(torch.corrcoef(torch.cat([x, turned], 1).T)[0, 1:].abs().max())
    sums = ref.CovarianceSums(1)
    sums.add(x, a)
    assert sums.estimates()[0] == pytest.approx(real, rel=0.5)


def test_check_line_gives_the_median_ratio_and_the_largest_gap():
    line = ref.check_line("m", 3, [0.2, 0.3, 0.5], [0.1, 0.3, 0.25])
    assert line == "check: m L3, 3 poles, real/estimate median 2.00, largest gap 0.250"
    # A zero estimate has no ratio, but it still counts in the gap.
    line = ref.check_line("m", 0, [0.2, 0.4], [0.0, 0.2])
    assert line == "check: m L0, 2 poles, real/estimate median 2.00, largest gap 0.200"
    assert ref.check_line("m", 1, [0.2], [0.0]).endswith("median nan, largest gap 0.200")
    assert ref.check_line("m", 1, [], []) == (
        "check: m L1, 0 poles, real/estimate median nan, largest gap 0.000"
    )
    with pytest.raises(ValueError):
        ref.check_line("m", 1, [0.2, 0.3], [0.1])
