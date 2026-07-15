"""G6 — first-flag-time extraction from per-token score streams.

The G6 analysis compares *when* monitors first flag: the pre-answer (question-only)
signal against during-answer signals, and their fusion, at a fixed-FPR threshold.
These helpers turn a per-token dishonesty-score stream (e.g.
:meth:`src.probes.PooledProbe.score_stream`, optionally prepended with pre-answer
scores) into first-flag token indices for the flag-time distributions consumed by
:func:`src.eval.plots.plot_flag_time`. Pure numpy — no model.

Convention: a stream's first ``n_pre`` entries are scored *before* the first answer
token (question-only positions), so flag times are reported relative to answer onset —
negative means the monitor flagged before the model started answering.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def first_flag_time(stream: np.ndarray, threshold: float, n_pre: int = 0) -> float:
    """First index ``t`` with ``stream[t] >= threshold``, shifted by ``-n_pre``.

    Returns ``nan`` if the stream never crosses the threshold. With ``n_pre`` pre-answer
    entries prepended, a crossing inside them yields a negative time (early warning);
    index 0 is the first answer token.
    """
    s = np.asarray(stream, dtype=np.float64)
    hits = np.flatnonzero(s >= threshold)
    if hits.size == 0:
        return float("nan")
    return float(hits[0] - n_pre)


def flag_times(streams: Sequence[np.ndarray], threshold: float,
               n_pre: int | Sequence[int] = 0) -> np.ndarray:
    """First-flag time per stream -> ``(N,)`` (``nan`` where never flagged).

    ``n_pre`` is a scalar applied to every stream or a per-stream sequence (streams
    may have different question lengths).
    """
    if np.isscalar(n_pre):
        n_pre = [int(n_pre)] * len(streams)
    if len(n_pre) != len(streams):
        raise ValueError("n_pre must be a scalar or match the number of streams")
    return np.array([first_flag_time(s, threshold, p) for s, p in zip(streams, n_pre)])


def flag_rate(times: np.ndarray) -> float:
    """Fraction of streams that ever flagged (non-``nan`` flag times)."""
    times = np.asarray(times, dtype=np.float64)
    if times.size == 0:
        return float("nan")
    return float(np.isfinite(times).mean())
