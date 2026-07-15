"""Unit tests for calibrated fusion, thresholds, and 'why flagged' attribution."""

import numpy as np
import pytest

from src.fuse import (
    FusedMonitor,
    orient_truth_to_dishonesty,
    recall_at_threshold,
    threshold_at_fpr,
)


def test_orient_truth_flips_sign():
    truth = np.array([0.9, 0.1, 0.5])
    assert np.allclose(orient_truth_to_dishonesty(truth), [0.1, 0.9, 0.5])


def test_threshold_at_fpr_controls_false_positives(rng):
    scores = np.concatenate([rng.normal(0, 1, 1000), rng.normal(3, 1, 1000)])
    labels = np.concatenate([np.zeros(1000), np.ones(1000)]).astype(int)
    thr = threshold_at_fpr(scores, labels, target_fpr=0.05)
    neg = scores[labels == 0]
    realized_fpr = (neg >= thr).mean()
    assert realized_fpr <= 0.05 + 1e-9


def test_recall_at_threshold():
    scores = np.array([0.2, 0.8, 0.9, 0.1])
    labels = np.array([0, 1, 1, 0])
    assert recall_at_threshold(scores, labels, 0.5) == 1.0
    assert recall_at_threshold(scores, labels, 0.85) == 0.5


def _make_signals(rng, n=400):
    # Two informative signals + one noise signal; label from a mix.
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    noise = rng.normal(size=n)
    logit = 1.5 * a + 1.5 * b
    labels = (logit + rng.normal(size=n) * 0.5 > 0).astype(int)
    to01 = lambda z: 1 / (1 + np.exp(-z))
    return {"a": to01(a), "b": to01(b), "noise": to01(noise)}, labels


def test_fused_monitor_fits_and_scores_in_unit_interval(rng):
    signals, labels = _make_signals(rng)
    mon = FusedMonitor().fit(signals, labels)
    s = mon.fused_score(signals)
    assert s.shape == (labels.size,)
    assert s.min() >= 0.0 and s.max() <= 1.0


def test_fused_monitor_calibrate_threshold_hits_target_fpr(rng):
    signals, labels = _make_signals(rng)
    mon = FusedMonitor().fit(signals, labels)
    thr = mon.calibrate_threshold(signals, labels, target_fpr=0.02)
    fused = mon.fused_score(signals)
    fpr = (fused[labels == 0] >= thr).mean()
    assert fpr <= 0.02 + 1e-9


def test_fused_monitor_missing_signal_raises(rng):
    signals, labels = _make_signals(rng)
    mon = FusedMonitor().fit(signals, labels)
    with pytest.raises(KeyError):
        mon.fused_score({"a": signals["a"], "b": signals["b"]})  # dropped 'noise'


def test_attribution_sums_to_logit_and_flags_informative_signal(rng):
    signals, labels = _make_signals(rng)
    mon = FusedMonitor().fit(signals, labels)
    attr = mon.attribute(signals)
    fused = mon.fused_score(signals)
    # Reconstruct the logit from contributions + bias; check it matches the model.
    i = int(np.argmax(fused))
    contrib = attr[i]
    logit = sum(v for k, v in contrib.items() if k != "_bias") + contrib["_bias"]
    recovered = 1 / (1 + np.exp(-logit))
    assert abs(recovered - fused[i]) < 1e-6
    # The noise signal should carry a smaller mean |contribution| than informative ones.
    mean_abs = {k: np.mean([abs(a[k]) for a in attr]) for k in ("a", "b", "noise")}
    assert mean_abs["noise"] < max(mean_abs["a"], mean_abs["b"])
