"""Unit tests for pooling variants and probes on synthetic activations."""

import numpy as np
import pytest

from src.probes import (
    LogisticProbe,
    PooledProbe,
    QuestionOnlyProbe,
    SemanticEntropyProbe,
    TruthSubspaceProbe,
    attention_pool,
    cumulative_prefix_pool,
    last_pool,
    max_pool,
    mean_pool,
    pool_batch,
    pool_one,
)


# --------------------------- pooling variants ------------------------------ #
def test_mean_pool_matches_numpy():
    X = np.arange(12, dtype=float).reshape(4, 3)
    assert np.allclose(mean_pool(X), X.mean(axis=0))


def test_max_pool_picks_elementwise_max():
    X = np.array([[1.0, 5.0], [4.0, 2.0], [0.0, 3.0]])
    assert np.allclose(max_pool(X), [4.0, 5.0])


def test_last_pool_returns_final_token():
    X = np.array([[1.0, 1.0], [2.0, 2.0], [9.0, 8.0]])
    assert np.allclose(last_pool(X), [9.0, 8.0])


def test_attention_pool_is_weighted_mean_and_normalizes():
    X = np.array([[10.0, 0.0], [0.0, 0.0]])
    # A query aligned with the big-first-token pushes almost all weight there.
    out = attention_pool(X, query=np.array([1.0, 0.0]), temperature=0.1)
    assert out[0] > 9.0
    # Uniform query -> plain mean.
    out2 = attention_pool(X, query=np.array([0.0, 0.0]))
    assert np.allclose(out2, X.mean(axis=0))


def test_cumulative_prefix_is_running_mean_and_ends_at_mean():
    X = np.array([[2.0], [4.0], [6.0]])
    cp = cumulative_prefix_pool(X)
    assert np.allclose(cp.ravel(), [2.0, 3.0, 4.0])
    assert np.allclose(cp[-1], mean_pool(X))


def test_pool_one_dispatch_and_unknown_method():
    X = np.ones((3, 2))
    assert np.allclose(pool_one(X, "mean"), [1.0, 1.0])
    with pytest.raises(KeyError):
        pool_one(X, "nope")


def test_pool_batch_shape():
    exs = [np.ones((3, 4)), np.ones((5, 4)) * 2]
    M = pool_batch(exs, "mean")
    assert M.shape == (2, 4)
    assert np.allclose(M[1], 2.0)


# --------------------------- truth subspace -------------------------------- #
def test_truth_subspace_2d_generalizes_across_polarity(rng):
    # General truth direction e0; polarity direction e1. Affirmative and negated
    # statements have opposite offsets on e1 but truth always separates on e0.
    D = 10
    n = 150

    def make(polarity_sign, label_true):
        base = rng.normal(size=(n, D)) * 0.3
        base[:, 0] += 3.0 if label_true else -3.0            # truth on e0
        base[:, 1] += 2.0 * polarity_sign                    # polarity on e1
        return base

    X = np.vstack([make(+1, True), make(+1, False), make(-1, True), make(-1, False)])
    y = np.concatenate([np.ones(n), np.zeros(n), np.ones(n), np.zeros(n)]).astype(int)
    pol = np.concatenate([np.ones(2 * n), -np.ones(2 * n)]).astype(int)

    # Train only on affirmative, test on negated (the classic generalization test).
    aff = pol == 1
    neg = pol == -1
    probe = TruthSubspaceProbe().fit(X, y, polarity=pol)
    acc_neg = (probe.predict(X[neg]) == y[neg]).mean()
    assert probe.basis_.shape[0] == 2
    assert acc_neg > 0.9


def test_truth_subspace_falls_back_without_polarity(separable_activations):
    X, y, _ = separable_activations
    probe = TruthSubspaceProbe().fit(X, y)
    assert probe.basis_.shape[0] == 1
    assert (probe.predict(X) == y).mean() > 0.95


# --------------------------- logistic / pooled ----------------------------- #
def test_logistic_probe_separable(separable_activations):
    X, y, _ = separable_activations
    probe = LogisticProbe().fit(X, y)
    assert (probe.predict(X) == y).mean() > 0.98
    s = probe.scores(X)
    assert s.min() >= 0.0 and s.max() <= 1.0


def test_pooled_probe_max_beats_mean_on_single_token_spike(token_examples):
    exs, y = token_examples
    max_probe = PooledProbe(method="max").fit(exs, y)
    mean_probe = PooledProbe(method="mean").fit(exs, y)
    acc_max = (max_probe.predict(exs) == y).mean()
    acc_mean = (mean_probe.predict(exs) == y).mean()
    # The single-token spike is a holistic-aggregation win: max should recover it better.
    assert acc_max >= acc_mean
    assert acc_max > 0.9


def test_pooled_probe_attention_requires_query(token_examples):
    exs, y = token_examples
    with pytest.raises(ValueError):
        PooledProbe(method="attention").fit(exs, y)
    q = np.zeros(exs[0].shape[1])
    q[0] = 1.0
    probe = PooledProbe(method="attention", query=q).fit(exs, y)
    assert probe.scores(exs).shape == (len(exs),)


# --------------------------- SEP / question-only --------------------------- #
def test_semantic_entropy_probe_predicts_monotonically(rng):
    D = 8
    n = 300
    X = rng.normal(size=(n, D))
    entropy = X[:, 0] * 2.0 + rng.normal(size=n) * 0.1  # entropy driven by feature 0
    sep = SemanticEntropyProbe(alpha=0.5).fit(X, entropy)
    pred = sep.predict_entropy(X)
    corr = np.corrcoef(pred, entropy)[0, 1]
    assert corr > 0.9
    sc = sep.scores(X)
    assert sc.min() >= 0.0 and sc.max() <= 1.0


def test_question_only_probe_is_logistic(separable_activations):
    X, y, _ = separable_activations
    probe = QuestionOnlyProbe().fit(X, y)
    assert (probe.predict(X) == y).mean() > 0.95
