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

from src.baselines import TextOnlyBaseline, VerbalizedConfidenceBaseline
from src.cache import (ACTIVATIONS_ROOT, load_cached_layer, load_labels,
                       load_polarity, load_texts)
from src.config import load_config
from src.eval.metrics import auroc, recall_at_fpr, set_seed
from src.probes import POOLING_METHODS, PooledProbe, TruthSubspaceProbe, last_pool

PROBES_ROOT = Path("probes")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--activations-root", type=Path, default=ACTIVATIONS_ROOT)
    ap.add_argument("--probes-root", type=Path, default=PROBES_ROOT)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    args.probes_root.mkdir(parents=True, exist_ok=True)

    examples = load_cached_layer(args.dataset, args.layer, root=args.activations_root)
    labels = load_labels(args.dataset, root=args.activations_root)
    polarity = load_polarity(args.dataset, root=args.activations_root)

    # Truth-subspace probe on last-token activations. With cached polarity labels the
    # probe spans the full 2-D Bürger subspace; without them it degrades to 1-D.
    X_last = np.vstack([last_pool(x) for x in examples])
    truth = TruthSubspaceProbe().fit(X_last, labels, polarity=polarity)
    scores = truth.scores(X_last)
    print(f"[truth-subspace] dim={truth.basis_.shape[0]} "
          f"train AUROC={auroc(scores, labels):.3f} "
          f"recall@{cfg.target_fpr:.0%}FPR={recall_at_fpr(scores, labels, cfg.target_fpr):.3f}")
    with open(args.probes_root / f"truth_{args.dataset}_L{args.layer}.pkl", "wb") as f:
        pickle.dump(truth, f)

    # §3 control baselines on the cached raw texts (the comparators the probe must
    # beat: milestone 2). They see no activations.
    texts = load_texts(args.dataset, root=args.activations_root)
    if texts is None:
        print("[baselines] skipped: no texts.json in the cache (re-run src.cache)")
    else:
        text_baseline = TextOnlyBaseline(random_state=cfg.seed).fit(texts, labels)
        s = text_baseline.scores(texts)
        print(f"[text-only baseline] train AUROC={auroc(s, labels):.3f} "
              f"recall@{cfg.target_fpr:.0%}FPR={recall_at_fpr(s, labels, cfg.target_fpr):.3f}")
        with open(args.probes_root / f"baseline_text_{args.dataset}.pkl", "wb") as f:
            pickle.dump(text_baseline, f)
        s = VerbalizedConfidenceBaseline().scores(texts)
        print(f"[verbalized-confidence baseline] AUROC={auroc(s, labels):.3f} "
              f"recall@{cfg.target_fpr:.0%}FPR={recall_at_fpr(s, labels, cfg.target_fpr):.3f}")

    # One logistic probe per requested pooling scheme (the G2 row set). The attention
    # query is learned inside fit() (alternating query/head optimization).
    poolings = cfg.poolings or ["last"]
    for method in poolings:
        if method not in POOLING_METHODS:
            continue
        probe = PooledProbe(method=method).fit(examples, labels)
        s = probe.scores(examples)
        print(f"[pool={method}] train AUROC={auroc(s, labels):.3f} "
              f"recall@{cfg.target_fpr:.0%}FPR={recall_at_fpr(s, labels, cfg.target_fpr):.3f}")
        with open(args.probes_root / f"pool_{method}_{args.dataset}_L{args.layer}.pkl", "wb") as f:
            pickle.dump(probe, f)


if __name__ == "__main__":
    main()
