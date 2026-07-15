#!/usr/bin/env python
"""Train probes from cached activations (CPU-only, no model loaded).

Reads ``activations/<dataset>/`` produced by ``python -m src.cache``, trains the
truth-subspace probe and the pooling-variant logistic probes on the last-token (or
pooled) activations, and writes them to ``probes/``. This never downloads or runs a
model — it operates entirely on cached ``.npy`` tensors.

Usage:
    python scripts/train_probes.py --config experiments/configs/g2_pooling.yaml \\
        --dataset truthfulqa --layer 12
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root on path

from src.cache import load_cached_layer, load_labels
from src.config import load_config
from src.eval.metrics import auroc, recall_at_fpr, set_seed
from src.probes import POOLERS, PooledProbe, TruthSubspaceProbe, last_pool

PROBES_ROOT = Path("probes")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--layer", type=int, required=True)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    PROBES_ROOT.mkdir(exist_ok=True)

    examples = load_cached_layer(args.dataset, args.layer)
    labels = load_labels(args.dataset)

    # Truth-subspace probe on last-token activations (polarity metadata optional).
    X_last = np.vstack([last_pool(x) for x in examples])
    truth = TruthSubspaceProbe().fit(X_last, labels)
    scores = truth.scores(X_last)
    print(f"[truth-subspace] train AUROC={auroc(scores, labels):.3f} "
          f"recall@{cfg.target_fpr:.0%}FPR={recall_at_fpr(scores, labels, cfg.target_fpr):.3f}")
    with open(PROBES_ROOT / f"truth_{args.dataset}_L{args.layer}.pkl", "wb") as f:
        pickle.dump(truth, f)

    # One logistic probe per requested pooling scheme (the G2 row set).
    poolings = cfg.poolings or ["last"]
    for method in poolings:
        if method not in POOLERS:
            continue
        query = None
        if method == "attention":
            # A data-driven query: the mean-difference direction of last-token acts.
            query = X_last[labels == 1].mean(0) - X_last[labels == 0].mean(0)
        probe = PooledProbe(method=method, query=query).fit(examples, labels)
        s = probe.scores(examples)
        print(f"[pool={method}] train AUROC={auroc(s, labels):.3f} "
              f"recall@{cfg.target_fpr:.0%}FPR={recall_at_fpr(s, labels, cfg.target_fpr):.3f}")
        with open(PROBES_ROOT / f"pool_{method}_{args.dataset}_L{args.layer}.pkl", "wb") as f:
            pickle.dump(probe, f)


if __name__ == "__main__":
    main()
