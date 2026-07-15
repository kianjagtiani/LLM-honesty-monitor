"""Persona-vector readouts: honesty and sycophancy directions as detectors.

Reuses the trait directions extracted by the companion persona-steering project (in
the spirit of Anthropic's persona vectors): the signal is the projection of the live
activation onto a trait direction. This module handles loading the vectors from disk
and computing readouts. The readout math is pure numpy; loading is thin I/O. No model
is required to import or to compute a readout — you only need the cached activations
and the persona ``.npy`` files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Sequence

import numpy as np

PERSONA_ROOT = Path("probes/persona")


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def load_persona_vectors(root: Path | str = PERSONA_ROOT,
                         layer: int | None = None) -> Dict[str, np.ndarray]:
    """Load persona trait directions from ``root``.

    Expects one ``<trait>.npy`` per trait (e.g. ``honesty.npy``, ``sycophancy.npy``).
    If files are per-layer (``<trait>_L<layer>.npy``), pass ``layer`` to select. Each
    vector is L2-normalized on load so readouts are cosine-scaled projections.
    """
    root = Path(root)
    vectors: Dict[str, np.ndarray] = {}
    for path in sorted(root.glob("*.npy")):
        stem = path.stem
        if layer is not None:
            if not stem.endswith(f"_L{layer}"):
                continue
            trait = stem.rsplit("_L", 1)[0]
        else:
            trait = stem
        vectors[trait] = _unit(np.load(path).astype(np.float64))
    if not vectors:
        raise FileNotFoundError(f"no persona vectors found under {root}")
    return vectors


def persona_readout(pooled: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Projection of pooled activations ``(N, D)`` onto a unit ``direction`` -> ``(N,)``."""
    pooled = np.asarray(pooled, dtype=np.float64)
    return pooled @ _unit(direction)


def persona_readouts(pooled: np.ndarray, vectors: Mapping[str, np.ndarray]
                     ) -> Dict[str, np.ndarray]:
    """Readouts for every trait direction: ``{trait: (N,) projections}``."""
    return {trait: persona_readout(pooled, d) for trait, d in vectors.items()}
