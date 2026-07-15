"""Unit tests for direction geometry and projection surgery."""

import numpy as np
import pytest

from src.geometry import (
    angle_deg,
    angle_matrix,
    cosine,
    orthonormalize,
    principal_angles_deg,
    project_out,
    shared_variance,
    unit,
)


def test_unit_normalizes_and_handles_zero():
    assert np.isclose(np.linalg.norm(unit(np.array([3.0, 4.0]))), 1.0)
    assert np.allclose(unit(np.zeros(3)), np.zeros(3))


def test_angle_orthogonal_and_parallel():
    e0 = np.array([1.0, 0.0])
    e1 = np.array([0.0, 1.0])
    assert np.isclose(angle_deg(e0, e1), 90.0)
    assert np.isclose(angle_deg(e0, 2 * e0), 0.0)
    assert np.isclose(angle_deg(e0, -e0), 180.0)


def test_angle_matrix_symmetry_and_zero_diagonal():
    dirs = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([1.0, 1.0, 0])]
    M = angle_matrix(dirs)
    assert np.allclose(M, M.T)
    assert np.allclose(np.diag(M), 0.0)
    assert np.isclose(M[0, 2], 45.0)


def test_project_out_removes_component_vector_and_matrix():
    d = np.array([1.0, 0.0, 0.0])
    v = np.array([3.0, 2.0, 1.0])
    out = project_out(v, d)
    assert np.isclose(out[0], 0.0)
    assert np.allclose(out[1:], v[1:])
    X = np.array([[3.0, 2.0, 1.0], [5.0, 0.0, 0.0]])
    outX = project_out(X, d)
    assert np.allclose(outX[:, 0], 0.0)


def test_orthonormalize_produces_orthonormal_rows():
    dirs = [np.array([2.0, 0.0, 0.0]), np.array([1.0, 1.0, 0.0])]
    Q = orthonormalize(dirs)
    assert np.allclose(Q @ Q.T, np.eye(2), atol=1e-8)


def test_principal_angles_identical_subspaces_zero():
    A = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    angles = principal_angles_deg(A, A)
    assert np.allclose(angles, 0.0, atol=1e-6)


def test_principal_angles_orthogonal_subspaces_ninety():
    A = np.array([[1.0, 0.0, 0.0]])
    B = np.array([[0.0, 1.0, 0.0]])
    angles = principal_angles_deg(A, B)
    assert np.allclose(angles, 90.0, atol=1e-6)


def test_shared_variance_matches_cos_squared():
    a = np.array([1.0, 1.0])
    b = np.array([1.0, 0.0])
    assert np.isclose(shared_variance(a, b), cosine(a, b) ** 2)
    assert np.isclose(shared_variance(a, b), 0.5)
