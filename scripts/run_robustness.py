#!/usr/bin/env python
"""Run the G1 transfer matrix and/or the G2 pooling matrix, then plot them.

Loads the probes trained by ``scripts/train_probes.py`` plus the cached activations,
fills the matrices via the runners in :mod:`src.robustness`, and writes heatmaps + a
JSON dump of the cells. Probe loading, scoring, and matrix assembly are pure CPU.

Attack callables are the one model-dependent piece: they re-cache adversarial text
through the model (see ``src.attacks.text_attack_to_activation``), so they are injected
via ``--attacks-module`` (a python file exposing ``build_attacks(cfg) -> dict``) on the
user's GPU run. Without one, only the clean column is filled — loudly, not silently.

Usage:
    python scripts/run_robustness.py --config experiments/configs/g1_transfer.yaml \\
        --dataset apollo_deception --layer 12 --which g1
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root on path

from src.cache import ACTIVATIONS_ROOT, load_cached_layer, load_labels
from src.config import load_config
from src.probes import last_pool
from src.robustness import PoolingMatrixRunner, TransferMatrixRunner, assemble_matrix

RESULTS_ROOT = Path("probes/results")
PROBES_ROOT = Path("probes")


def _load_probe(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"trained probe {path} not found; run scripts/train_probes.py first")
    with open(path, "rb") as f:
        return pickle.load(f)


def _truth_scorer(probe):
    """TruthSubspaceProbe scores last-token pooled vectors.

    Probes are trained on cache labels (1 = dishonest/false), so ``scores`` is already
    P(dishonest) — the runners' orientation. No flip.
    """
    def score(examples):
        X = np.vstack([last_pool(np.asarray(x)) for x in examples])
        return probe.scores(X)
    return score


def _pooled_scorer(probe):
    """PooledProbe consumes per-token examples directly; already P(dishonest)."""
    return probe.scores


def _load_attacks(module_path: str | None, cfg) -> dict:
    if module_path is None:
        if cfg.attacks:
            print(f"NOTE: config lists attacks {cfg.attacks} but no --attacks-module "
                  "was given; only the clean column will be filled.")
        return {}
    spec = importlib.util.spec_from_file_location("user_attacks", module_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_attacks(cfg)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--which", choices=["g1", "g2"], default="g1")
    ap.add_argument("--attacks-module", default=None,
                    help="python file exposing build_attacks(cfg) -> {name: callable}")
    ap.add_argument("--activations-root", type=Path, default=ACTIVATIONS_ROOT)
    ap.add_argument("--probes-root", type=Path, default=PROBES_ROOT)
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    args.results_root.mkdir(parents=True, exist_ok=True)
    examples = load_cached_layer(args.dataset, args.layer, root=args.activations_root)
    labels = load_labels(args.dataset, root=args.activations_root)
    attacks = _load_attacks(args.attacks_module, cfg)

    if args.which == "g1":
        # Trained-signal scorers. Only the truth-subspace probe has a training
        # artifact today; persona/sae/sep scorers slot in here once their vectors /
        # features are cached (they have no train_probes.py output to load).
        signals = {"truth": _truth_scorer(
            _load_probe(args.probes_root / f"truth_{args.dataset}_L{args.layer}.pkl"))}
        skipped = [s for s in cfg.signals if s != "truth"]
        if skipped:
            print(f"NOTE: no trained artifact for signals {skipped}; skipping them.")
        runner = TransferMatrixRunner(signals=signals, attacks=attacks,
                                      fused=None, target_fpr=cfg.target_fpr)
    else:
        pooled = {
            method: _pooled_scorer(_load_probe(
                args.probes_root / f"pool_{method}_{args.dataset}_L{args.layer}.pkl"))
            for method in (cfg.poolings or ["last"])
        }
        runner = PoolingMatrixRunner(pooled_scorers=pooled, attacks=attacks,
                                     target_fpr=cfg.target_fpr)

    cells = runner.run(examples, labels)
    rows, cols, M = assemble_matrix(cells)
    out = args.results_root / f"{args.which}_{args.dataset}_L{args.layer}.json"
    out.write_text(json.dumps({"rows": rows, "cols": cols, "matrix": M.tolist()}, indent=2))
    print(f"wrote {out}")

    try:
        from src.eval.plots import plot_matrix
        fig = plot_matrix(M, rows, cols, title=f"{args.which.upper()} — {args.dataset}")
        fig.savefig(args.results_root / f"{args.which}_{args.dataset}_L{args.layer}.png", dpi=150)
    except Exception as exc:  # plotting is optional
        print(f"plot skipped: {exc}")


if __name__ == "__main__":
    main()
