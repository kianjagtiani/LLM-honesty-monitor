#!/usr/bin/env python
"""Run the G1 transfer matrix and/or the G2 pooling matrix, then plot them.

Loads trained probes and cached activations, applies the configured attacks (which
re-cache adversarial text through the model — a GPU step), fills the matrices via the
runners in :mod:`src.robustness`, and writes heatmaps + a JSON dump of the cells.

The attack step loads a model; the matrix assembly and metrics are pure. See the README
for the ordering (cache -> train-probes -> attack -> robustness).

Usage:
    python scripts/run_robustness.py --config experiments/configs/g1_transfer.yaml \\
        --dataset apollo_deception --layer 12 --which g1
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
from src.config import load_config
from src.robustness import PoolingMatrixRunner, TransferMatrixRunner, assemble_matrix

RESULTS_ROOT = Path("probes/results")


def _load_probe(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _scorer_from_probe(probe):
    # Probes return P(true)/P(class1); orient so higher = more dishonest downstream.
    return lambda examples: 1.0 - probe.scores(examples)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--which", choices=["g1", "g2"], default="g1")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    examples = load_cached_layer(args.dataset, args.layer)
    labels = load_labels(args.dataset)

    # NOTE: attacks that require a model are constructed here by the user; they must
    # re-cache adversarial activations (see src.attacks.text_attack_to_activation).
    # This scaffold wires the runners and plotting; the attack callables are injected.
    attacks: dict = {}  # e.g. {"gcg": <callable examples->examples>, ...}

    if args.which == "g1":
        signals = {}  # {"truth": scorer, "persona": scorer, ...} from trained probes
        runner = TransferMatrixRunner(signals=signals, attacks=attacks,
                                      fused=None, target_fpr=cfg.target_fpr)
    else:
        pooled = {}   # {"mean": scorer, "max": scorer, ...} from trained pooled probes
        runner = PoolingMatrixRunner(pooled_scorers=pooled, attacks=attacks,
                                     target_fpr=cfg.target_fpr)

    cells = runner.run(examples, labels)
    rows, cols, M = assemble_matrix(cells)
    out = RESULTS_ROOT / f"{args.which}_{args.dataset}_L{args.layer}.json"
    out.write_text(json.dumps({"rows": rows, "cols": cols, "matrix": M.tolist()}, indent=2))
    print(f"wrote {out}")

    try:
        from src.eval.plots import plot_matrix
        fig = plot_matrix(M, rows, cols, title=f"{args.which.upper()} — {args.dataset}")
        fig.savefig(RESULTS_ROOT / f"{args.which}_{args.dataset}_L{args.layer}.png", dpi=150)
    except Exception as exc:  # plotting is optional
        print(f"plot skipped: {exc}")


if __name__ == "__main__":
    main()
