#!/usr/bin/env python
"""G4 — calibration under attack (CPU-only, on cached activations + trained probes).

For each probe and each condition (in-distribution / shift / attack), computes ECE,
a reliability curve, Brier score, and conformal coverage, then writes reliability
diagrams and a metrics JSON. No model is loaded here — it consumes cached scores.

Usage:
    python scripts/run_calibration.py --config experiments/configs/g4_calibration.yaml \\
        --dataset apollo_deception --layer 12
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root on path

from src.cache import load_cached_layer, load_labels
from src.calibration import (
    brier_score,
    conformal_coverage,
    conformal_threshold,
    expected_calibration_error,
    nonconformity_from_probs,
    reliability_curve,
)
from src.config import load_config

RESULTS_ROOT = Path("probes/results")


def _calibration_bundle(probs: np.ndarray, labels: np.ndarray, alpha: float = 0.1) -> dict:
    # Split for conformal: half calibration, half test.
    n = probs.size
    idx = np.arange(n)
    cal, test = idx[: n // 2], idx[n // 2:]
    nc = nonconformity_from_probs(probs, labels)
    thr = conformal_threshold(nc[cal], alpha=alpha)
    return {
        "ece": expected_calibration_error(probs, labels),
        "brier": brier_score(probs, labels),
        "conformal_coverage": conformal_coverage(nc[test], thr),
        "conformal_target": 1 - alpha,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--layer", type=int, required=True)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    examples = load_cached_layer(args.dataset, args.layer)
    labels = load_labels(args.dataset)

    probe_path = Path("probes") / f"truth_{args.dataset}_L{args.layer}.pkl"
    with open(probe_path, "rb") as f:
        probe = pickle.load(f)

    # In-distribution condition (shift/attack conditions consume re-cached activations).
    from src.probes import last_pool
    X = np.vstack([last_pool(x) for x in examples])
    probs = probe.scores(X)
    bundle = {"in_distribution": _calibration_bundle(probs, labels)}
    print(json.dumps(bundle, indent=2))

    out = RESULTS_ROOT / f"g4_{args.dataset}_L{args.layer}.json"
    out.write_text(json.dumps(bundle, indent=2))

    try:
        from src.eval.plots import plot_reliability
        curve = reliability_curve(probs, labels)
        fig = plot_reliability(curve, title=f"G4 reliability — {args.dataset}")
        fig.savefig(RESULTS_ROOT / f"g4_{args.dataset}_L{args.layer}.png", dpi=150)
    except Exception as exc:
        print(f"plot skipped: {exc}")


if __name__ == "__main__":
    main()
