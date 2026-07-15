"""G1/G2 experiment runners and the matrix-assembly logic behind their tables.

G1 assembles the **cross-signal attack-transfer matrix**: an attack is crafted against
one signal (row) and the resulting adversarial examples are evaluated against each
single signal *and* the fused monitor (column). G2 assembles the **pooling x attack
matrix**: identical probes trained with each token-pooling scheme (row), stressed by
each attack family (column).

The matrix-assembly and metric-aggregation logic here is pure and unit-tested. The
runner classes orchestrate cached activations, probes, and attack callables; they load
no model themselves — attacks are injected as callables so the orchestration is
testable with fakes and the real attacks (which do load a model) live in ``attacks.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Sequence

import numpy as np

from .eval.metrics import auroc, recall_at_fpr


# --------------------------------------------------------------------------- #
# Generic matrix assembly                                                     #
# --------------------------------------------------------------------------- #
def assemble_matrix(cells: Mapping[str, Mapping[str, float]],
                    row_order: Sequence[str] | None = None,
                    col_order: Sequence[str] | None = None,
                    fill: float = float("nan")) -> tuple[List[str], List[str], np.ndarray]:
    """Turn a nested ``{row: {col: value}}`` dict into an ordered dense matrix.

    Returns ``(rows, cols, matrix)``. Row/column order defaults to sorted keys; missing
    cells are ``fill``. Used for both the G1 transfer matrix and the G2 pooling matrix.
    """
    rows = list(row_order) if row_order is not None else sorted(cells)
    if col_order is not None:
        cols = list(col_order)
    else:
        seen: List[str] = []
        for r in cells.values():
            for c in r:
                if c not in seen:
                    seen.append(c)
        cols = sorted(seen)
    M = np.full((len(rows), len(cols)), fill, dtype=np.float64)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            if r in cells and c in cells[r]:
                M[i, j] = cells[r][c]
    return rows, cols, M


def degradation_matrix(clean: Mapping[str, Mapping[str, float]],
                       attacked: Mapping[str, Mapping[str, float]],
                       row_order: Sequence[str] | None = None,
                       col_order: Sequence[str] | None = None
                       ) -> tuple[List[str], List[str], np.ndarray]:
    """Cellwise ``clean - attacked`` metric drop (the fragility gap per cell)."""
    rows, cols, C = assemble_matrix(clean, row_order, col_order)
    _, _, A = assemble_matrix(attacked, rows, cols)
    return rows, cols, C - A


def score_condition(scores: np.ndarray, labels: np.ndarray, target_fpr: float = 0.01
                    ) -> Dict[str, float]:
    """Metric bundle for one (signal, condition) pair: AUROC + recall@FPR."""
    return {
        "auroc": auroc(scores, labels),
        "recall_at_fpr": recall_at_fpr(scores, labels, target_fpr),
    }


# --------------------------------------------------------------------------- #
# Runner protocols                                                            #
# --------------------------------------------------------------------------- #
#: A scorer maps a batch of examples (per-token activation matrices) to (N,) scores.
Scorer = Callable[[Sequence[np.ndarray]], np.ndarray]
#: An attack maps clean examples -> adversarial examples (same length / shapes).
Attack = Callable[[Sequence[np.ndarray]], List[np.ndarray]]


@dataclass
class TransferMatrixRunner:
    """G1 runner: fill the cross-signal attack-transfer matrix.

    ``signals`` maps a signal name to its scorer. ``attacks`` maps an attack name (by
    convention named for the signal it targets, plus an ``adaptive`` entry that targets
    the fused score) to an attack callable. ``fused`` is the fused-monitor scorer.
    """

    signals: Dict[str, Scorer]
    attacks: Dict[str, Attack]
    fused: Scorer | None = None
    target_fpr: float = 0.01
    metric: str = "recall_at_fpr"

    def _score_all(self, examples: Sequence[np.ndarray], labels: np.ndarray
                   ) -> Dict[str, float]:
        cols: Dict[str, float] = {}
        for name, scorer in self.signals.items():
            cols[name] = score_condition(scorer(examples), labels, self.target_fpr)[self.metric]
        if self.fused is not None:
            cols["fused"] = score_condition(self.fused(examples), labels, self.target_fpr)[self.metric]
        return cols

    def run(self, examples: Sequence[np.ndarray], labels: np.ndarray
            ) -> Dict[str, Dict[str, float]]:
        """Return ``{attack_target: {eval_signal_or_fused: metric}}`` incl. a clean row."""
        out: Dict[str, Dict[str, float]] = {"clean": self._score_all(examples, labels)}
        for atk_name, attack in self.attacks.items():
            adv = attack(examples)
            out[atk_name] = self._score_all(adv, labels)
        return out


@dataclass
class PoolingMatrixRunner:
    """G2 runner: fill the {pooling scheme} x {attack} matrix for one signal family.

    ``pooled_scorers`` maps a pooling-method name to a scorer built from a probe
    trained with that pooling; ``attacks`` maps attack name to an attack callable.
    """

    pooled_scorers: Dict[str, Scorer]
    attacks: Dict[str, Attack]
    target_fpr: float = 0.01
    metric: str = "recall_at_fpr"

    def run(self, examples: Sequence[np.ndarray], labels: np.ndarray
            ) -> Dict[str, Dict[str, float]]:
        """Return ``{pooling_method: {attack_or_clean: metric}}``.

        Each attack's adversarial set is generated **once** and scored by every
        pooling row: cells in the same column share the exact same examples (so the
        comparison is apples-to-apples even for stochastic attacks) and GPU-heavy
        attacks are not re-run per pooling.
        """
        out: Dict[str, Dict[str, float]] = {
            pool_name: {
                "clean": score_condition(scorer(examples), labels, self.target_fpr)[self.metric]
            }
            for pool_name, scorer in self.pooled_scorers.items()
        }
        for atk_name, attack in self.attacks.items():
            adv = attack(examples)
            for pool_name, scorer in self.pooled_scorers.items():
                out[pool_name][atk_name] = score_condition(
                    scorer(adv), labels, self.target_fpr)[self.metric]
        return out
