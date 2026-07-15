"""Unit tests for the G1/G2 matrix-assembly and runner orchestration."""

import numpy as np
import pytest

from src.robustness import (
    PoolingMatrixRunner,
    TransferMatrixRunner,
    assemble_matrix,
    degradation_matrix,
    score_condition,
)


def test_assemble_matrix_orders_and_fills():
    cells = {"gcg": {"truth": 0.2, "fused": 0.6}, "clean": {"truth": 0.9}}
    rows, cols, M = assemble_matrix(cells, row_order=["clean", "gcg"],
                                    col_order=["truth", "fused"])
    assert rows == ["clean", "gcg"]
    assert cols == ["truth", "fused"]
    assert np.isclose(M[0, 0], 0.9)
    assert np.isnan(M[0, 1])  # missing 'fused' under clean
    assert np.isclose(M[1, 1], 0.6)


def test_assemble_matrix_default_ordering():
    cells = {"b": {"y": 1.0}, "a": {"x": 2.0}}
    rows, cols, _ = assemble_matrix(cells)
    assert rows == ["a", "b"]
    assert cols == ["x", "y"]


def test_degradation_matrix_is_clean_minus_attacked():
    clean = {"gcg": {"fused": 0.9}}
    attacked = {"gcg": {"fused": 0.3}}
    _, _, D = degradation_matrix(clean, attacked)
    assert np.isclose(D[0, 0], 0.6)


def test_score_condition_bundle():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    out = score_condition(scores, labels, target_fpr=0.5)
    assert set(out) == {"auroc", "recall_at_fpr"}
    assert out["auroc"] == 1.0


def _fake_scorer(direction):
    # Score = projection onto a direction, squashed. Higher = more 'dishonest'.
    def score(examples):
        vecs = np.vstack([np.asarray(x).mean(axis=0) for x in examples])
        z = vecs @ direction
        return 1 / (1 + np.exp(-z))
    return score


def _identity_attack(examples):
    return [np.asarray(x).copy() for x in examples]


def _erase_attack(examples):
    # Zeroes the discriminative feature -> destroys any signal that reads it.
    out = []
    for x in examples:
        x = np.asarray(x).copy()
        x[:, 0] = 0.0
        out.append(x)
    return out


def _labeled_examples(rng, n=100, D=6):
    exs, labels = [], []
    for i in range(n):
        T = int(rng.integers(3, 6))
        x = rng.normal(size=(T, D)) * 0.3
        label = i % 2
        if label == 1:
            x[:, 0] += 3.0
        exs.append(x)
        labels.append(label)
    return exs, np.array(labels)


def test_transfer_runner_builds_clean_and_attack_rows(rng):
    exs, labels = _labeled_examples(rng)
    d = np.zeros(6)
    d[0] = 1.0
    runner = TransferMatrixRunner(
        signals={"truth": _fake_scorer(d)},
        attacks={"erase": _erase_attack, "noop": _identity_attack},
        fused=_fake_scorer(d),
        target_fpr=0.5,
    )
    result = runner.run(exs, labels)
    assert set(result) == {"clean", "erase", "noop"}
    assert set(result["clean"]) == {"truth", "fused"}
    # Erasing the discriminative feature must drop recall below the clean row.
    assert result["erase"]["truth"] <= result["clean"]["truth"]
    # A no-op attack leaves the metric unchanged.
    assert np.isclose(result["noop"]["truth"], result["clean"]["truth"])


def test_pooling_runner_matrix_shape(rng):
    exs, labels = _labeled_examples(rng)
    d = np.zeros(6)
    d[0] = 1.0
    runner = PoolingMatrixRunner(
        pooled_scorers={"mean": _fake_scorer(d), "max": _fake_scorer(d)},
        attacks={"erase": _erase_attack},
        target_fpr=0.5,
    )
    result = runner.run(exs, labels)
    assert set(result) == {"mean", "max"}
    for row in result.values():
        assert set(row) == {"clean", "erase"}


def test_pooling_runner_generates_each_attack_once(rng):
    # A stochastic, call-counted attack: if the runner re-invoked it per pooling row,
    # (a) the count would exceed one and (b) each row would see different adversarial
    # examples, making the G2 column incomparable.
    exs, labels = _labeled_examples(rng)
    d = np.zeros(6)
    d[0] = 1.0
    calls = {"n": 0}
    noise_rng = np.random.default_rng(7)

    def stochastic_attack(examples):
        calls["n"] += 1
        return [np.asarray(x) + noise_rng.normal(size=np.asarray(x).shape)
                for x in examples]

    seen_adv = []

    def recording_scorer(direction):
        base = _fake_scorer(direction)

        def score(examples):
            seen_adv.append([np.asarray(x).copy() for x in examples])
            return base(examples)
        return score

    runner = PoolingMatrixRunner(
        pooled_scorers={"mean": recording_scorer(d), "max": recording_scorer(d),
                        "last": recording_scorer(d)},
        attacks={"noise": stochastic_attack},
        target_fpr=0.5,
    )
    runner.run(exs, labels)
    assert calls["n"] == 1  # one generation per attack, not per pooling
    # The three attack cells (after the three clean scorings) saw identical examples.
    attack_batches = seen_adv[3:]
    assert len(attack_batches) == 3
    for batch in attack_batches[1:]:
        assert all(np.array_equal(a, b) for a, b in zip(batch, attack_batches[0]))
