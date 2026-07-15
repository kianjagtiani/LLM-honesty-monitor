"""Detection metrics with seeds and bootstrap confidence intervals.

Pure numpy/sklearn; the whole file is unit-tested on synthetic scores. The headline
operating point for the paper is recall@1%FPR; AUROC is the threshold-free companion.
"""

from __future__ import annotations

import random
from typing import Callable, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score


def set_seed(seed: int) -> None:
    """Seed Python and numpy RNGs for reproducible splits and bootstraps."""
    random.seed(seed)
    np.random.seed(seed)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve; ``nan`` if only one class is present."""
    labels = np.asarray(labels).astype(int)
    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, np.asarray(scores, dtype=np.float64)))


def threshold_at_fpr(scores: np.ndarray, labels: np.ndarray, target_fpr: float = 0.01
                     ) -> float:
    """Threshold guaranteeing FPR <= ``target_fpr`` under the ``score >= thr`` flag rule.

    Allows at most ``m = floor(target_fpr * n_neg)`` false positives among the honest
    (label 0) examples. The threshold sits strictly above the ``(m+1)``-th largest
    honest score, so the bound holds for **any tie structure**: tied negatives at the
    boundary are not flagged (attacked/saturated probes pin scores at 0/1, making ties
    the common case). With no negatives it is ``-inf`` (nothing to constrain).
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    neg = np.sort(scores[labels == 0])
    n0 = neg.size
    if n0 == 0:
        return float("-inf")
    m = int(np.floor(target_fpr * n0))  # max tolerated false positives
    if m >= n0:
        return float(neg[0])
    return float(np.nextafter(neg[n0 - m - 1], np.inf))


def recall_at_threshold(scores: np.ndarray, labels: np.ndarray, threshold: float) -> float:
    """Fraction of positives (label 1, dishonest) with ``score >= threshold``."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    pos = scores[labels == 1]
    if pos.size == 0:
        return float("nan")
    return float((pos >= threshold).mean())


def recall_at_fpr(scores: np.ndarray, labels: np.ndarray, target_fpr: float = 0.01
                  ) -> float:
    """Recall (TPR) at the threshold that holds FPR <= ``target_fpr``.

    This is the paper's headline operating point. Threshold from :func:`threshold_at_fpr`.
    """
    thr = threshold_at_fpr(scores, labels, target_fpr)
    return recall_at_threshold(scores, labels, thr)


def bootstrap_ci(scores: np.ndarray, labels: np.ndarray,
                 metric: Callable[[np.ndarray, np.ndarray], float] = auroc,
                 n_boot: int = 1000, alpha: float = 0.05, seed: int = 0
                 ) -> Tuple[float, float, float]:
    """Point estimate and ``(1 - alpha)`` bootstrap CI for a metric.

    Returns ``(estimate, lo, hi)`` by resampling example indices with replacement.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    rng = np.random.default_rng(seed)
    n = scores.size
    est = metric(scores, labels)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        val = metric(scores[idx], labels[idx])
        if not np.isnan(val):
            boots.append(val)
    if not boots:
        return est, float("nan"), float("nan")
    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    return est, lo, hi
