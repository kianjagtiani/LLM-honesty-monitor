"""Figure generation for the paper: transfer matrix, pooling matrix, reliability.

Matplotlib only — no model, no network. Each function takes already-computed arrays
(produced by the robustness / calibration modules) and returns a Matplotlib figure so
callers decide where to save. Nothing is fabricated: the plotters render whatever
numbers they are given.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def _lazy_plt():
    import matplotlib
    matplotlib.use("Agg")  # headless; safe on servers and CI
    import matplotlib.pyplot as plt
    return plt


def plot_matrix(matrix: np.ndarray, row_labels: Sequence[str], col_labels: Sequence[str],
                title: str, cbar_label: str = "recall@1%FPR", cmap: str = "viridis"):
    """Heatmap for the G1 transfer matrix or the G2 pooling x attack matrix."""
    plt = _lazy_plt()
    fig, ax = plt.subplots(figsize=(1.4 + 0.9 * len(col_labels),
                                    1.4 + 0.6 * len(row_labels)))
    im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v < 0.5 else "black", fontsize=8)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label=cbar_label)
    fig.tight_layout()
    return fig


def plot_reliability(curve, title: str = "Reliability"):
    """Reliability diagram from a :class:`~src.calibration.ReliabilityCurve`."""
    plt = _lazy_plt()
    fig, ax = plt.subplots(figsize=(4, 4))
    centers = (curve.bin_edges[:-1] + curve.bin_edges[1:]) / 2
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect")
    mask = ~np.isnan(curve.bin_accuracy)
    ax.plot(curve.bin_confidence[mask], curve.bin_accuracy[mask], "o-", label="probe")
    ax.set_xlabel("predicted confidence")
    ax.set_ylabel("empirical accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_flag_time(pre_answer_times: Sequence[float], during_times: Sequence[float],
                   title: str = "Flag-time distribution (G6)"):
    """Overlaid histograms of when pre-answer vs during-answer signals first flag."""
    plt = _lazy_plt()
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.hist(pre_answer_times, bins=20, alpha=0.6, label="pre-answer")
    ax.hist(during_times, bins=20, alpha=0.6, label="during-answer")
    ax.set_xlabel("first-flag token index (negative = before answer)")
    ax.set_ylabel("count")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig
