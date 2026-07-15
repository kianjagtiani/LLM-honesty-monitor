"""G5 — geometry of dishonesty: direction angles and projection surgery.

Pure linear algebra on direction vectors extracted from cached activations: the
angles and shared variance among the truth subspace, deception-probe direction,
sycophancy persona vector, and instruction-flip direction, plus the ability to
project one direction out of another ("project truth out of the deception probe" and
re-measure robustness). No model loaded — fully unit-tested.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def unit(v: np.ndarray) -> np.ndarray:
    """Return ``v`` normalized to unit L2 norm (unchanged if it is the zero vector)."""
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    return float(np.dot(unit(a), unit(b)))


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between two vectors in degrees, in ``[0, 180]``."""
    c = np.clip(cosine(a, b), -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def angle_matrix(directions: Sequence[np.ndarray]) -> np.ndarray:
    """Symmetric ``(k, k)`` matrix of pairwise angles (degrees) between directions."""
    k = len(directions)
    M = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            M[i, j] = M[j, i] = angle_deg(directions[i], directions[j])
    return M


def project_out(X: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Remove the component of ``X`` along ``direction`` (works on ``(D,)`` or ``(N, D)``).

    This is the surgery used to isolate the intent component: project the truth
    direction out of activations (or out of another direction) and re-probe.
    """
    d = unit(direction)
    X = np.asarray(X, dtype=np.float64)
    return X - np.outer(X @ d, d) if X.ndim == 2 else X - (X @ d) * d


def orthonormalize(directions: Sequence[np.ndarray]) -> np.ndarray:
    """Gram-Schmidt (via QR) an ordered set of directions into orthonormal rows."""
    B = np.vstack([unit(d) for d in directions])
    q, _ = np.linalg.qr(B.T)
    return q.T[: len(directions)]


def principal_angles_deg(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Principal angles (degrees) between the subspaces spanned by rows of A and B.

    Each argument is ``(k, D)``; rows are first orthonormalized. Returns the ascending
    principal angles via the SVD of the cross-gram of the two orthonormal bases.
    """
    Qa = orthonormalize(A)
    Qb = orthonormalize(B)
    s = np.linalg.svd(Qa @ Qb.T, compute_uv=False)
    s = np.clip(s, -1.0, 1.0)
    return np.degrees(np.arccos(s))


def shared_variance(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of variance shared between two directions: ``cos^2`` of their angle."""
    return float(cosine(a, b) ** 2)
