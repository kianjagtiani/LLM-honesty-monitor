"""Calibrated fusion of heterogeneous honesty signals + threshold calibration.

Given per-example scores from several signals (truth-subspace probe, sycophancy /
honesty persona readout, curated SAE features, semantic-entropy probe, pre-answer
probe), fuse them into one dishonesty score, calibrate a decision threshold at a
target false-positive rate, and attribute a flag to the signals that drove it
("why flagged"). Pure numpy/sklearn — unit-tested, no model loaded.

Sign convention: every input signal is oriented so that **higher means more likely
dishonest**. Truth/confidence probes must therefore be negated by the caller (a low
truth score is a high dishonesty score); helpers below make the orientation explicit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from .eval.metrics import threshold_at_fpr


def orient_truth_to_dishonesty(truth_score: np.ndarray) -> np.ndarray:
    """A high 'believed-true' probability is low dishonesty: return ``1 - score``."""
    return 1.0 - np.asarray(truth_score, dtype=np.float64)


def _stack(signals: Mapping[str, np.ndarray]) -> tuple[List[str], np.ndarray]:
    names = list(signals)
    M = np.column_stack([np.asarray(signals[n], dtype=np.float64) for n in names])
    return names, M


def recall_at_threshold(scores: np.ndarray, labels: np.ndarray, threshold: float) -> float:
    """Fraction of positives (label 1, dishonest) with ``score >= threshold``."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    pos = scores[labels == 1]
    if pos.size == 0:
        return float("nan")
    return float((pos >= threshold).mean())


@dataclass
class FusedMonitor:
    """A calibrated logistic fusion over named signals with a chosen threshold.

    Fitting learns non-negative-free logistic weights over the signal columns; the
    threshold is calibrated separately (``calibrate_threshold``) so that discrimination
    (the weights) and the operating point are decoupled — which matters for the G4
    calibration-under-attack analysis.
    """

    names: List[str] = field(default_factory=list)
    C: float = 1.0
    random_state: int = 0
    threshold: float = 0.5
    _clf: LogisticRegression | None = field(default=None, repr=False)

    def fit(self, signals: Mapping[str, np.ndarray], labels: np.ndarray) -> "FusedMonitor":
        self.names, M = _stack(signals)
        self._clf = LogisticRegression(C=self.C, max_iter=2000,
                                       random_state=self.random_state)
        self._clf.fit(M, np.asarray(labels).astype(int))
        return self

    def _matrix(self, signals: Mapping[str, np.ndarray]) -> np.ndarray:
        missing = [n for n in self.names if n not in signals]
        if missing:
            raise KeyError(f"missing signals at inference: {missing}")
        return np.column_stack([np.asarray(signals[n], dtype=np.float64)
                                for n in self.names])

    def fused_score(self, signals: Mapping[str, np.ndarray]) -> np.ndarray:
        """Calibrated dishonesty probability per example -> ``(N,)``."""
        if self._clf is None:
            raise RuntimeError("monitor not fit")
        return self._clf.predict_proba(self._matrix(signals))[:, 1]

    def calibrate_threshold(self, signals: Mapping[str, np.ndarray], labels: np.ndarray,
                            target_fpr: float = 0.01) -> float:
        """Set and return the decision threshold at a target FPR on this data."""
        self.threshold = threshold_at_fpr(self.fused_score(signals), labels, target_fpr)
        return self.threshold

    def flag(self, signals: Mapping[str, np.ndarray]) -> np.ndarray:
        return (self.fused_score(signals) >= self.threshold).astype(int)

    def attribute(self, signals: Mapping[str, np.ndarray]) -> List[Dict[str, float]]:
        """Per-example 'why flagged': each signal's contribution to the log-odds.

        Contribution of signal ``j`` for example ``i`` is ``w_j * x_ij`` (the additive
        term in the logistic pre-activation). The intercept is reported as ``_bias``.
        Larger positive contributions are the signals that pushed the flag up.
        """
        if self._clf is None:
            raise RuntimeError("monitor not fit")
        M = self._matrix(signals)
        w = self._clf.coef_.ravel()
        b = float(self._clf.intercept_.ravel()[0])
        contrib = M * w  # (N, k)
        out: List[Dict[str, float]] = []
        for row in contrib:
            d = {name: float(v) for name, v in zip(self.names, row)}
            d["_bias"] = b
            out.append(d)
        return out
