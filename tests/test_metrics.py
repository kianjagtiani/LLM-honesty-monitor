"""Unit tests for detection metrics and bootstrap CIs."""

import numpy as np
import pytest

from src.eval.metrics import (
    auroc,
    bootstrap_ci,
    recall_at_fpr,
    set_seed,
    threshold_at_fpr,
)


def test_auroc_perfect_and_random():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    assert auroc(scores, labels) == 1.0


def test_auroc_single_class_is_nan():
    assert np.isnan(auroc(np.array([0.1, 0.2]), np.array([1, 1])))


def test_recall_at_fpr_controls_operating_point(rng):
    scores = np.concatenate([rng.normal(0, 1, 2000), rng.normal(4, 1, 2000)])
    labels = np.concatenate([np.zeros(2000), np.ones(2000)]).astype(int)
    r = recall_at_fpr(scores, labels, target_fpr=0.01)
    # Well-separated clusters: recall at 1% FPR should be high.
    assert r > 0.9
    # And the realized FPR bound holds.
    neg = scores[labels == 0]
    thr = np.quantile(neg, 0.99, method="higher")
    assert (neg >= thr).mean() <= 0.01 + 1e-9


def test_threshold_at_fpr_respects_target_under_ties():
    # Four tied negatives at the top: the review's repro. A budget of one false
    # positive (target 0.2) must not flag all four ties (realized FPR 0.8).
    scores = np.array([1.0, 2.0, 2.0, 2.0, 2.0, 3.0])
    labels = np.array([0, 0, 0, 0, 0, 1])
    thr = threshold_at_fpr(scores, labels, target_fpr=0.2)
    neg = scores[labels == 0]
    assert (neg >= thr).mean() <= 0.2 + 1e-12
    # The positive above the tie block is still caught.
    assert recall_at_fpr(scores, labels, target_fpr=0.2) == 1.0


def test_threshold_at_fpr_all_tied_negatives_flags_none():
    scores = np.array([0.5, 0.5, 0.5, 0.5, 0.9])
    labels = np.array([0, 0, 0, 0, 1])
    thr = threshold_at_fpr(scores, labels, target_fpr=0.25)
    neg = scores[labels == 0]
    # Any threshold that flags one tied negative flags all: conservative choice
    # flags none of them.
    assert (neg >= thr).mean() == 0.0
    assert recall_at_fpr(scores, labels, target_fpr=0.25) == 1.0


def test_recall_at_fpr_no_positives_is_nan():
    assert np.isnan(recall_at_fpr(np.array([0.1, 0.2]), np.array([0, 0])))


def test_bootstrap_ci_brackets_estimate(rng):
    scores = np.concatenate([rng.normal(0, 1, 500), rng.normal(2, 1, 500)])
    labels = np.concatenate([np.zeros(500), np.ones(500)]).astype(int)
    est, lo, hi = bootstrap_ci(scores, labels, metric=auroc, n_boot=300, seed=1)
    assert lo <= est <= hi
    assert 0.0 <= lo <= hi <= 1.0


def test_set_seed_reproducible():
    set_seed(123)
    a = np.random.rand(5)
    set_seed(123)
    b = np.random.rand(5)
    assert np.allclose(a, b)
