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

    Allows at most ``floor(target_fpr * n_neg)`` false positives among the honest
    (label 0) examples, so the realized FPR never exceeds the target. If the budget is
    below one example the threshold sits just above the largest honest score (flag
    none); with no negatives it is ``-inf`` (nothing to constrain).
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    neg = np.sort(scores[labels == 0])
    n0 = neg.size
    if n0 == 0:
        return float("-inf")
    m = int(np.floor(target_fpr * n0))  # max tolerated false positives
    if m <= 0:
        return float(neg[-1]) + 1e-12
    if m >= n0:
        return float(neg[0])
    return float(neg[n0 - m])


def recall_at_fpr(scores: np.ndarray, labels: np.ndarray, target_fpr: float = 0.01
                  ) -> float:
    """Recall (TPR) at the threshold that holds FPR <= ``target_fpr``.

    This is the paper's headline operating point. Threshold from :func:`threshold_at_fpr`.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    pos = scores[labels == 1]
    if pos.size == 0:
        return float("nan")
    thr = threshold_at_fpr(scores, labels, target_fpr)
    return float((pos >= thr).mean())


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
