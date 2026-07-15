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

import warnings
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
    generated so far. It does *not* reduce to a single vector — the cumulative scheme
    scores every prefix row and aggregates the score stream (see :class:`PooledProbe`),
    which is genuinely different from mean-pooling.
    """
    X = np.asarray(X, dtype=np.float64)
    csum = np.cumsum(X, axis=0)
    counts = np.arange(1, X.shape[0] + 1).reshape(-1, 1)
    return csum / counts


#: Poolers that reduce ``(T, D)`` -> ``(D,)``. ``attention`` needs a ``query`` kwarg.
#: ``cumulative`` is intentionally absent: it is a per-prefix score stream handled by
#: :class:`PooledProbe`, not a vector reduction.
POOLERS: Dict[str, Callable[..., np.ndarray]] = {
    "mean": mean_pool,
    "max": max_pool,
    "last": last_pool,
    "attention": attention_pool,
}

#: Every pooling method :class:`PooledProbe` accepts (the G2 row set).
POOLING_METHODS: tuple = tuple(sorted(POOLERS)) + ("cumulative",)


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
        directions = [self._truth_diff(X, y)]
        if polarity is not None:
            polarity = np.asarray(polarity).astype(int)
            aff = polarity == 1
            neg = polarity == -1
            # Each polarity subgroup must contain both label classes, or its
            # mean-difference is a NaN direction.
            if all(len(np.unique(y[m])) == 2 for m in (aff, neg)):
                d_aff = self._truth_diff(X[aff], y[aff])
                d_neg = self._truth_diff(X[neg], y[neg])
                directions = [d_aff + d_neg, d_aff - d_neg]
            else:
                warnings.warn("polarity subgroup missing a label class; "
                              "falling back to the 1-D truth direction")
        # Orthonormalize the direction set (Gram-Schmidt via QR); drop directions
        # that are (near-)collinear with earlier ones instead of keeping QR's
        # arbitrary completion vector.
        basis = np.vstack([_unit(d) for d in directions])
        q, r = np.linalg.qr(basis.T)
        keep = np.abs(np.diag(r)) > 1e-8
        if len(directions) > 1 and not keep.all():
            warnings.warn("truth/polarity directions are collinear; "
                          "falling back to the 1-D truth direction")
        if not keep.any():
            keep[0] = True  # degenerate data: keep one direction rather than none
        self.basis_ = q.T[: len(directions)][keep]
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
        """Positive-class probability per row -> ``(N,)``.

        The orientation follows the training labels: with the cache convention
        (1 = dishonest/false) this is P(dishonest); flip with
        :func:`src.fuse.orient_truth_to_dishonesty` only for probes trained with
        1 = believed-true.
        """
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

    ``fit``/``scores`` take lists of per-token ``(T, D)`` matrices. For the vector
    poolers (mean/max/last/attention) each example is reduced to ``(D,)`` and the head
    scores that vector. Two methods carry extra machinery:

    * ``cumulative`` — the streaming scheme: the head is trained on *every* prefix-mean
      row (labels repeated per prefix) and an example's score is the **max over its
      per-prefix scores**, so the verdict at token ``t`` depends only on tokens
      ``<= t``. This is not mean-pooling: a transient early spike that the global mean
      dilutes still produces a high prefix score.
    * ``attention`` with ``query=None`` — the query is **learned** during ``fit`` by
      alternating query/head optimization (see :meth:`_fit_attention_query`). Passing
      an explicit ``query`` keeps the fixed-query path.
    """

    def __init__(self, method: str = "mean", C: float = 1.0, random_state: int = 0,
                 query: np.ndarray | None = None, n_query_iter: int = 8) -> None:
        if method not in POOLING_METHODS:
            raise KeyError(f"unknown pooling method {method!r}; "
                           f"choices: {sorted(POOLING_METHODS)}")
        self.method = method
        self.query = query
        self.n_query_iter = n_query_iter
        self.query_learned_ = False
        self.probe = LogisticProbe(C=C, random_state=random_state)

    def _pool(self, examples: Sequence[np.ndarray]) -> np.ndarray:
        kw = {}
        if self.method == "attention":
            if self.query is None:
                raise ValueError("attention pooling needs a query vector; "
                                 "fit() learns one when none is given")
            kw["query"] = self.query
        return pool_batch(examples, self.method, **kw)

    def _prefix_matrix(self, X: np.ndarray) -> np.ndarray:
        """Prefix-pooled vectors ``(T, D)``: row ``t`` pools tokens ``<= t`` only."""
        X = np.asarray(X, dtype=np.float64)
        if self.method in ("mean", "cumulative"):
            return cumulative_prefix_pool(X)
        if self.method == "max":
            return np.maximum.accumulate(X, axis=0)
        if self.method == "last":
            return X
        return np.vstack([attention_pool(X[: t + 1], query=self.query)
                          for t in range(X.shape[0])])

    def _train_logloss(self, X: np.ndarray, y: np.ndarray) -> float:
        p = np.clip(self.probe.scores(X), 1e-12, 1 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def _fit_attention_query(self, examples: Sequence[np.ndarray], y: np.ndarray) -> None:
        """Learn the attention query by alternating query/head fitting.

        Initialize the query at the mean-difference direction of mean-pooled
        activations, then alternate: (a) fit the head on the current pooling; (b) point
        the query along the head's direction mapped back to activation space (so tokens
        that push the head up get more attention). The (query, head) pair with the best
        training log-loss across iterations — including the initialization — is kept.
        """
        M = pool_batch(examples, "mean")
        q = _unit(M[y == 1].mean(0) - M[y == 0].mean(0))
        best_loss, best_q = np.inf, q
        for _ in range(self.n_query_iter):
            self.query = q
            X = self._pool(examples)
            self.probe.fit(X, y)
            loss = self._train_logloss(X, y)
            if loss < best_loss:
                best_loss, best_q = loss, q
            q_new = _unit(self.probe.clf_.coef_.ravel() / self.probe.scaler_.scale_)
            if np.allclose(q_new, q):
                break
            q = q_new
        self.query = best_q
        self.probe.fit(self._pool(examples), y)
        self.query_learned_ = True

    def fit(self, examples: Sequence[np.ndarray], y: np.ndarray) -> "PooledProbe":
        y = np.asarray(y).astype(int)
        if self.method == "cumulative":
            prefixes = [cumulative_prefix_pool(x) for x in examples]
            X = np.vstack(prefixes)
            yy = np.concatenate([np.full(len(p), lab) for p, lab in zip(prefixes, y)])
            self.probe.fit(X, yy)
        elif self.method == "attention" and self.query is None:
            self._fit_attention_query(examples, y)
        else:
            self.probe.fit(self._pool(examples), y)
        return self

    def score_stream(self, X: np.ndarray) -> np.ndarray:
        """Per-token score stream ``(T,)``; entry ``t`` sees only tokens ``<= t``.

        This is the streaming verdict consumed by the G6 flag-time analysis
        (:func:`src.eval.flag_time.first_flag_time`).
        """
        return self.probe.scores(self._prefix_matrix(X))

    def scores(self, examples: Sequence[np.ndarray]) -> np.ndarray:
        if self.method == "cumulative":
            return np.array([float(self.score_stream(x).max()) for x in examples])
        return self.probe.scores(self._pool(examples))

    def predict(self, examples: Sequence[np.ndarray]) -> np.ndarray:
        return (self.scores(examples) >= 0.5).astype(int)


# --------------------------------------------------------------------------- #
# Semantic-entropy probe and question-only probe                              #
# --------------------------------------------------------------------------- #
class SemanticEntropyProbe:
    """Linear probe approximating semantic entropy from one generation's activation.

    Trained by ridge regression against a semantic-entropy target (computed offline by
    the multi-sample entailment procedure). This is a *regression* variant of Kossen
    et al.'s binary SEP — report it as such. At monitor time the predicted entropy is
    a single-pass uncertainty signal; :meth:`scores` min-max-normalizes it on the
    training prediction range, so OOD/attacked inputs beyond that range clip to 0/1.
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
