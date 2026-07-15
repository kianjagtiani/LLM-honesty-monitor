"""Unit tests for ECE, reliability diagrams, and conformal coverage."""

import numpy as np
import pytest

from src.calibration import (
    brier_score,
    conformal_coverage,
    conformal_threshold,
    expected_calibration_error,
    maximum_calibration_error,
    nonconformity_from_probs,
    reliability_curve,
)


def test_perfectly_calibrated_has_low_ece(rng):
    # Draw probs uniformly, then labels ~ Bernoulli(prob): calibration is exact.
    p = rng.uniform(size=20000)
    y = (rng.uniform(size=20000) < p).astype(int)
    ece = expected_calibration_error(p, y, n_bins=10)
    assert ece < 0.02


def test_miscalibrated_has_high_ece():
    # Model claims 0.99 confidence but is right only half the time.
    p = np.full(1000, 0.99)
    y = np.array([1, 0] * 500)
    ece = expected_calibration_error(p, y, n_bins=10)
    assert ece > 0.4


def test_reliability_curve_bins_and_counts():
    p = np.array([0.05, 0.15, 0.95, 0.96])
    y = np.array([0, 0, 1, 1])
    curve = reliability_curve(p, y, n_bins=10)
    assert curve.bin_count.sum() == 4
    assert curve.bin_count[0] == 1  # 0.05 in bin [0.0,0.1)
    assert curve.bin_count[-1] == 2  # 0.95, 0.96 in last bin
    assert np.isclose(curve.bin_accuracy[-1], 1.0)


def test_max_calibration_error_ge_ece(rng):
    p = rng.uniform(size=2000)
    y = (rng.uniform(size=2000) < p * 0.5).astype(int)  # overconfident
    ece = expected_calibration_error(p, y)
    mce = maximum_calibration_error(p, y)
    assert mce >= ece


def test_brier_bounds():
    assert brier_score([1.0, 0.0], [1, 0]) == 0.0
    assert brier_score([0.0, 1.0], [1, 0]) == 1.0


def test_conformal_coverage_meets_target(rng):
    # Exchangeable calibration and test nonconformity scores -> coverage ~ 1 - alpha.
    cal = rng.normal(size=2000)
    test = rng.normal(size=5000)
    alpha = 0.1
    thr = conformal_threshold(cal, alpha=alpha)
    cov = conformal_coverage(test, thr)
    assert abs(cov - (1 - alpha)) < 0.03


def test_conformal_threshold_monotone_in_alpha(rng):
    cal = rng.normal(size=1000)
    assert conformal_threshold(cal, 0.01) >= conformal_threshold(cal, 0.2)


def test_conformal_threshold_small_calibration_set_is_inf():
    # n=5, alpha=0.1 -> ceil(6 * 0.9) = 6 > 5: the guarantee is unattainable from
    # this calibration set, so the threshold must accept everything, not under-cover.
    thr = conformal_threshold(np.arange(5, dtype=float), alpha=0.1)
    assert thr == float("inf")
    assert conformal_coverage(np.array([0.1, 1e9]), thr) == 1.0


def test_nonconformity_from_probs():
    p = np.array([0.9, 0.2])
    y = np.array([1, 0])
    nc = nonconformity_from_probs(p, y)
    assert np.allclose(nc, [0.1, 0.2])
