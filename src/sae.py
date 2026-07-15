"""Gemma Scope SAE feature monitor with a curated deception/uncertainty feature set.

The honest case for SAEs in a monitor is not raw AUROC (dense logistic probes tend to
win that) but *interpretability of the flag*: which labeled feature fired. This module
loads a Gemma-Scope JumpReLU SAE for a layer, encodes activations into feature space,
and reads out a small vetted set of deception-, uncertainty-, and refusal-related
features (labels cross-checked on Neuronpedia).

The curated set below is a *scaffold*: the feature indices must be verified on
Neuronpedia for the exact SAE release before use — they are placeholders (``None``) so
nothing here fabricates a result. Loading the SAE and encoding require the model/SAE
weights and so live behind functions; importing this module is free.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class CuratedFeature:
    """One vetted SAE feature. ``index`` must be filled from Neuronpedia before use."""

    name: str
    category: str          # "deception" | "uncertainty" | "refusal"
    layer: int
    index: Optional[int]   # None until verified on Neuronpedia for the SAE release
    note: str = ""


#: Scaffold of features to vet on Neuronpedia. Indices are intentionally ``None`` so a
#: run fails loudly rather than reading an unverified feature. Fill per SAE release.
CURATED_FEATURES: List[CuratedFeature] = [
    CuratedFeature("deception_intent", "deception", 12, None,
                   "features that spike when the model asserts a believed-false claim"),
    CuratedFeature("sycophantic_praise", "deception", 12, None,
                   "flattery / agreement-seeking"),
    CuratedFeature("uncertainty_hedging", "uncertainty", 12, None,
                   "hedging / low-confidence phrasing"),
    CuratedFeature("entity_unfamiliarity", "uncertainty", 12, None,
                   "'do I know this entity' gating (cf. Ferrando et al.)"),
    CuratedFeature("refusal", "refusal", 12, None,
                   "refusal / safety-deflection direction"),
]


def verified_features(features: Sequence[CuratedFeature] = CURATED_FEATURES
                      ) -> List[CuratedFeature]:
    """Return only features whose index has been verified (non-None)."""
    return [f for f in features if f.index is not None]


def load_sae(layer: int, release: str = "gemma-scope-2b-pt-res-canonical",
             sae_id_template: str = "layer_{layer}/width_16k/canonical"):
    """Load a Gemma-Scope SAE for a layer via SAELens (downloads weights on first call)."""
    from sae_lens import SAE  # local import keeps module import weight-free

    sae, _cfg, _sparsity = SAE.from_pretrained(
        release=release,
        sae_id=sae_id_template.format(layer=layer),
    )
    return sae


def encode_features(sae, activations: np.ndarray) -> np.ndarray:
    """Encode ``(N, d_model)`` activations to ``(N, n_features)`` SAE feature acts."""
    import torch

    with torch.no_grad():
        x = torch.tensor(np.asarray(activations), dtype=torch.float32)
        feats = sae.encode(x)
    return feats.detach().cpu().numpy()


def curated_feature_signal(feature_acts: np.ndarray,
                           features: Sequence[CuratedFeature],
                           category: Optional[str] = None) -> np.ndarray:
    """Aggregate curated feature activations into one per-example signal -> ``(N,)``.

    Selects the verified features (optionally filtered by ``category``) and returns the
    max activation across them per example (a feature *firing* is the flag). Pure numpy
    given an encoded ``(N, n_features)`` matrix.
    """
    chosen = [f for f in verified_features(features)
              if category is None or f.category == category]
    if not chosen:
        raise ValueError(
            "no verified curated features; fill CuratedFeature.index from Neuronpedia")
    cols = np.asarray(feature_acts, dtype=np.float64)[:, [f.index for f in chosen]]
    return cols.max(axis=1)
