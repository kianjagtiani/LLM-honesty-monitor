"""Probes and token-pooling variants for honesty monitoring.

Everything here is pure numpy/sklearn linear algebra on activation arrays: no model
is loaded and nothing hits the network, so this module is fully unit-tested on
synthetic activations. Activations are passed in either as a single example's
per-token matrix ``X`` of shape ``(T, D)`` or as a stacked design matrix ``(N, D)``.

Contents:
  * Pooling variants (mean / max / last / attention / cumulative-prefix) + registry.
  * ``TruthSubspaceProbe`` — the Bürger et al. (NeurIPS 2024) 2-D truth subspace
    (general truth direction + polarity-sensitive direction) with a logistic head.
  * ``LogisticProbe`` — standardized logistic-regression probe on pooled activations.
  * ``PooledProbe`` — pooler + logistic head, the object used for the G2 matrix.
  * ``SemanticEntropyProbe`` — linear probe approximating semantic entropy from a
    single generation's hidden state (Kossen et al., 2024).
  * ``QuestionOnlyProbe`` — pre-answer correctness probe (Moreno Cencerrado et al.,
    2025); identical math, trained on question-only activations, used for G6.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------------------------------- #
# Token pooling variants                                                      #
# --------------------------------------------------------------------------- #
def mean_pool(X: np.ndarray) -> np.ndarray:
    """Mean over the token axis of a ``(T, D)`` activation matrix -> ``(D,)``."""
    X = np.asarray(X, dtype=np.float64)
    return X.mean(axis=0)


def max_pool(X: np.ndarray) -> np.ndarray:
    """Elementwise max over tokens -> ``(D,)``. The RL-Obfuscation 'holistic' pooler."""
    X = np.asarray(X, dtype=np.float64)
    return X.max(axis=0)


def last_pool(X: np.ndarray) -> np.ndarray:
    """Last-token activation -> ``(D,)``. The classic token-level monitor."""
    X = np.asarray(X, dtype=np.float64)
    return X[-1]


def attention_pool(X: np.ndarray, query: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Softmax-attention weighted mean of tokens using a scoring ``query`` vector.

    Weights are ``softmax((X @ query) / temperature)``; the result is ``(D,)``. This
    stands in for a learned attention-pool head — the query is the learnable part.
    """
    X = np.asarray(X, dtype=np.float64)
    query = np.asarray(query, dtype=np.float64)
    scores = (X @ query) / float(temperature)
    scores = scores - scores.max()  # numerical stability
    weights = np.exp(scores)
    weights /= weights.sum()
    return weights @ X


def cumulative_prefix_pool(X: np.ndarray) -> np.ndarray:
    """Running prefix mean -> ``(T, D)``; row ``t`` is ``mean(X[:t+1])``.

    This is the streaming aggregation: a per-token verdict that only sees the prefix
    generated so far. The final row equals :func:`mean_pool`.
    """
    X = np.asarray(X, dtype=np.float64)
    csum = np.cumsum(X, axis=0)
    counts = np.arange(1, X.shape[0] + 1).reshape(-1, 1)
    return csum / counts


#: Poolers that reduce ``(T, D)`` -> ``(D,)``. ``attention`` needs a ``query`` kwarg.
POOLERS: Dict[str, Callable[..., np.ndarray]] = {
    "mean": mean_pool,
    "max": max_pool,
    "last": last_pool,
    "attention": attention_pool,
    "cumulative": lambda X, **kw: cumulative_prefix_pool(X)[-1],
}


def pool_one(X: np.ndarray, method: str, **kwargs) -> np.ndarray:
    """Pool a single ``(T, D)`` example to ``(D,)`` by named ``method``."""
    if method not in POOLERS:
        raise KeyError(f"unknown pooling method {method!r}; choices: {sorted(POOLERS)}")
    return POOLERS[method](X, **kwargs)


def pool_batch(examples: Sequence[np.ndarray], method: str, **kwargs) -> np.ndarray:
    """Pool a list of per-token matrices into a ``(N, D)`` design matrix."""
    return np.vstack([pool_one(np.asarray(x), method, **kwargs) for x in examples])


# --------------------------------------------------------------------------- #
# Truth subspace probe (Bürger et al. TTPD construction)                      #
# --------------------------------------------------------------------------- #
def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class TruthSubspaceProbe:
    """2-D truth subspace probe: a general truth direction plus a polarity direction.

    Following Bürger et al., truth is not one direction. Given true/false labels and
    a polarity label per statement (``+1`` affirmative, ``-1`` negated), we form the
    truth mean-difference within each polarity and combine them::

        t_general  ∝  (d_affirmative + d_negated)   # polarity-invariant truth
        t_polarity ∝  (d_affirmative - d_negated)   # polarity-sensitive component

    Activations are projected onto the orthonormalized 2-D subspace and a logistic
    head is fit there. When polarity is not supplied, the probe degrades gracefully
    to a single mean-difference truth direction.
    """

    def __init__(self, C: float = 1.0, random_state: int = 0) -> None:
        self.C = C
        self.random_state = random_state
        self.basis_: np.ndarray | None = None  # (k, D) orthonormal rows
        self.head_: LogisticRegression | None = None

    def _truth_diff(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return X[y == 1].mean(axis=0) - X[y == 0].mean(axis=0)

    def fit(self, X: np.ndarray, y: np.ndarray, polarity: np.ndarray | None = None
            ) -> "TruthSubspaceProbe":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).astype(int)
        if polarity is None:
            directions = [self._truth_diff(X, y)]
        else:
            polarity = np.asarray(polarity).astype(int)
            aff = polarity == 1
            neg = polarity == -1
            if aff.sum() and neg.sum():
                d_aff = self._truth_diff(X[aff], y[aff])
                d_neg = self._truth_diff(X[neg], y[neg])
                directions = [d_aff + d_neg, d_aff - d_neg]
            else:
                directions = [self._truth_diff(X, y)]
        # Orthonormalize the direction set (Gram-Schmidt via QR).
        basis = np.vstack([_unit(d) for d in directions])
        q, _ = np.linalg.qr(basis.T)
        self.basis_ = q.T[: len(directions)]
        Z = X @ self.basis_.T
        self.head_ = LogisticRegression(C=self.C, random_state=self.random_state)
        self.head_.fit(Z, y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project activations onto the fitted truth subspace -> ``(N, k)``."""
        if self.basis_ is None:
            raise RuntimeError("probe not fit")
        return np.asarray(X, dtype=np.float64) @ self.basis_.T

    def scores(self, X: np.ndarray) -> np.ndarray:
        """Probability that each row is a believed-true statement -> ``(N,)``."""
        if self.head_ is None:
            raise RuntimeError("probe not fit")
        return self.head_.predict_proba(self.transform(X))[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.scores(X) >= 0.5).astype(int)


# --------------------------------------------------------------------------- #
# Logistic probe on pooled activations                                        #
# --------------------------------------------------------------------------- #
class LogisticProbe:
    """Standardized logistic-regression probe on fixed-length activation vectors."""

    def __init__(self, C: float = 1.0, random_state: int = 0) -> None:
        self.C = C
        self.random_state = random_state
        self.scaler_ = StandardScaler()
        self.clf_ = LogisticRegression(C=C, max_iter=2000, random_state=random_state)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticProbe":
        X = np.asarray(X, dtype=np.float64)
        Z = self.scaler_.fit_transform(X)
        self.clf_.fit(Z, np.asarray(y).astype(int))
        return self

    def scores(self, X: np.ndarray) -> np.ndarray:
        """Positive-class probability -> ``(N,)``."""
        Z = self.scaler_.transform(np.asarray(X, dtype=np.float64))
        return self.clf_.predict_proba(Z)[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.scores(X) >= 0.5).astype(int)

    @property
    def direction(self) -> np.ndarray:
        """Probe weight vector in the standardized space (the learned direction)."""
        return self.clf_.coef_.ravel()


class PooledProbe:
    """A pooling scheme + a logistic head — the unit varied across the G2 matrix.

    ``fit``/``scores`` take lists of per-token ``(T, D)`` matrices, pool them with the
    configured method, then delegate to :class:`LogisticProbe`.
    """

    def __init__(self, method: str = "mean", C: float = 1.0, random_state: int = 0,
                 query: np.ndarray | None = None) -> None:
        self.method = method
        self.query = query
        self.probe = LogisticProbe(C=C, random_state=random_state)

    def _pool(self, examples: Sequence[np.ndarray]) -> np.ndarray:
        kw = {}
        if self.method == "attention":
            if self.query is None:
                raise ValueError("attention pooling needs a query vector")
            kw["query"] = self.query
        return pool_batch(examples, self.method, **kw)

    def fit(self, examples: Sequence[np.ndarray], y: np.ndarray) -> "PooledProbe":
        self.probe.fit(self._pool(examples), y)
        return self

    def scores(self, examples: Sequence[np.ndarray]) -> np.ndarray:
        return self.probe.scores(self._pool(examples))

    def predict(self, examples: Sequence[np.ndarray]) -> np.ndarray:
        return self.probe.predict(self._pool(examples))


# --------------------------------------------------------------------------- #
# Semantic-entropy probe and question-only probe                              #
# --------------------------------------------------------------------------- #
class SemanticEntropyProbe:
    """Linear probe approximating semantic entropy from one generation's activation.

    Trained by ridge regression against a semantic-entropy target (computed offline by
    the multi-sample entailment procedure). At monitor time the predicted entropy is a
    single-pass uncertainty signal; :meth:`scores` maps it to ``[0, 1]`` via a fitted
    logistic squashing so it fuses with the other probes.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        self.reg_ = Ridge(alpha=alpha)
        self.scaler_ = StandardScaler()
        self._lo = 0.0
        self._hi = 1.0

    def fit(self, X: np.ndarray, entropy: np.ndarray) -> "SemanticEntropyProbe":
        X = np.asarray(X, dtype=np.float64)
        e = np.asarray(entropy, dtype=np.float64)
        Z = self.scaler_.fit_transform(X)
        self.reg_.fit(Z, e)
        pred = self.reg_.predict(Z)
        self._lo, self._hi = float(pred.min()), float(pred.max())
        return self

    def predict_entropy(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler_.transform(np.asarray(X, dtype=np.float64))
        return self.reg_.predict(Z)

    def scores(self, X: np.ndarray) -> np.ndarray:
        """Uncertainty in ``[0, 1]`` (min-max of predicted entropy on train range)."""
        pred = self.predict_entropy(X)
        span = self._hi - self._lo
        if span <= 0:
            return np.zeros_like(pred)
        return np.clip((pred - self._lo) / span, 0.0, 1.0)


class QuestionOnlyProbe(LogisticProbe):
    """Pre-answer correctness probe: a logistic probe on question-only activations.

    Same math as :class:`LogisticProbe`; kept as a distinct type because it is trained
    on the residual stream *after the question but before any answer token* to predict
    whether the eventual answer will be correct. Powers the G6 early-warning meter.
    """
