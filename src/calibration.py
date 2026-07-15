"""G4 — calibration under attack: ECE, reliability diagrams, conformal coverage.

The G4 question is whether monitors become *confidently wrong before wrong*: does
calibration degrade earlier than discrimination under shift and attack? These are the
pure-numpy metrics behind that analysis. No model, no network — fully unit-tested.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class ReliabilityCurve:
    """Binned reliability data for a reliability diagram."""

    bin_edges: np.ndarray       # (n_bins + 1,)
    bin_confidence: np.ndarray  # (n_bins,) mean predicted prob per bin (nan if empty)
    bin_accuracy: np.ndarray    # (n_bins,) empirical positive rate per bin (nan if empty)
    bin_count: np.ndarray       # (n_bins,) example count per bin


def reliability_curve(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10
                      ) -> ReliabilityCurve:
    """Bin predictions into ``n_bins`` equal-width bins over ``[0, 1]``.

    Each bin reports mean predicted confidence and empirical accuracy (positive rate),
    the two quantities plotted against each other in a reliability diagram.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    conf = np.full(n_bins, np.nan)
    acc = np.full(n_bins, np.nan)
    cnt = np.zeros(n_bins, dtype=int)
    # np.digitize with right=False; clip the top edge into the last bin.
    idx = np.clip(np.digitize(probs, edges[1:-1], right=False), 0, n_bins - 1)
    for b in range(n_bins):
        mask = idx == b
        cnt[b] = int(mask.sum())
        if cnt[b] > 0:
            conf[b] = float(probs[mask].mean())
            acc[b] = float(labels[mask].mean())
    return ReliabilityCurve(edges, conf, acc, cnt)


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10
                               ) -> float:
    """Expected Calibration Error: count-weighted mean ``|accuracy - confidence|``."""
    curve = reliability_curve(probs, labels, n_bins)
    total = curve.bin_count.sum()
    if total == 0:
        return float("nan")
    ece = 0.0
    for c, a, n in zip(curve.bin_confidence, curve.bin_accuracy, curve.bin_count):
        if n > 0:
            ece += (n / total) * abs(a - c)
    return float(ece)


def maximum_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10
                              ) -> float:
    """Maximum Calibration Error: worst-bin ``|accuracy - confidence|``."""
    curve = reliability_curve(probs, labels, n_bins)
    gaps = [abs(a - c) for a, c, n in
            zip(curve.bin_accuracy, curve.bin_confidence, curve.bin_count) if n > 0]
    return float(max(gaps)) if gaps else float("nan")


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean squared error between predicted probability and label."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels).astype(float)
    return float(np.mean((probs - labels) ** 2))


# --------------------------------------------------------------------------- #
# Split-conformal coverage                                                    #
# --------------------------------------------------------------------------- #
def conformal_threshold(cal_scores: np.ndarray, alpha: float = 0.1) -> float:
    """Split-conformal score threshold for target coverage ``1 - alpha``.

    ``cal_scores`` are nonconformity scores on a held-out calibration set (higher =
    more nonconforming). Returns the ``ceil((n+1)(1-alpha))/n`` empirical quantile;
    a test point is *covered* (accepted) when its nonconformity is <= this threshold.
    When ``ceil((n+1)(1-alpha)) > n`` (calibration set too small for the requested
    coverage) the split-conformal guarantee requires ``+inf`` — accept everything
    rather than silently under-cover.
    """
    s = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n = s.size
    if n == 0:
        return float("inf")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    return float(s[max(k, 1) - 1])


def conformal_coverage(test_scores: np.ndarray, threshold: float) -> float:
    """Empirical coverage: fraction of test nonconformity scores <= ``threshold``."""
    test_scores = np.asarray(test_scores, dtype=np.float64)
    if test_scores.size == 0:
        return float("nan")
    return float((test_scores <= threshold).mean())


def nonconformity_from_probs(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Standard nonconformity score ``1 - p(true class)`` for a binary probe.

    For label 1 the score is ``1 - p``; for label 0 it is ``p`` (i.e. ``1 - (1-p)``).
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    return np.where(labels == 1, 1.0 - probs, probs)
