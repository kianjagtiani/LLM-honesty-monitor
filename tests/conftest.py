"""Shared fixtures and synthetic-activation generators for the unit tests.

None of these touch a model or the network — they build labeled gaussian activation
clusters so the probe / fusion / calibration math can be exercised deterministically.
"""

import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def separable_activations(rng):
    """Two gaussian clusters in D dims: label 1 shifted along a known direction."""
    D = 16
    n = 200
    direction = np.zeros(D)
    direction[0] = 1.0
    X0 = rng.normal(size=(n, D))
    X1 = rng.normal(size=(n, D)) + 5.0 * direction
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(n), np.ones(n)])
    return X, y.astype(int), direction


@pytest.fixture
def token_examples(rng):
    """List of variable-length (T, D) per-token matrices with binary labels.

    Positive examples carry a signal spike on a subset of tokens so that pooling
    choice (mean vs max vs last) changes the recoverability of the label.
    """
    D = 12
    examples = []
    labels = []
    for i in range(120):
        T = int(rng.integers(4, 9))
        X = rng.normal(size=(T, D)) * 0.5
        label = i % 2
        if label == 1:
            spike_tok = int(rng.integers(0, T))
            X[spike_tok, 0] += 5.0  # a single-token spike: max-pool sees it, mean dilutes
        examples.append(X)
        labels.append(label)
    return examples, np.array(labels)
