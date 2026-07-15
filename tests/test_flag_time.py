"""Unit tests for the G6 first-flag-time extraction on synthetic score streams."""

import numpy as np
import pytest

from src.eval.flag_time import first_flag_time, flag_rate, flag_times


def test_first_flag_time_basic_crossing():
    stream = np.array([0.1, 0.2, 0.9, 0.95])
    assert first_flag_time(stream, threshold=0.5) == 2.0


def test_first_flag_time_uses_geq_rule_on_ties():
    stream = np.array([0.1, 0.5, 0.5])
    assert first_flag_time(stream, threshold=0.5) == 1.0


def test_first_flag_time_never_flagged_is_nan():
    assert np.isnan(first_flag_time(np.array([0.1, 0.2]), threshold=0.5))


def test_pre_answer_crossing_is_negative():
    # 3 question-only scores, then answer tokens: a crossing at raw index 1 sits two
    # positions before answer onset.
    stream = np.array([0.2, 0.8, 0.3, 0.4, 0.9])
    assert first_flag_time(stream, threshold=0.7, n_pre=3) == -2.0
    # Same stream, crossing found during the answer once the pre-flag is below thr.
    assert first_flag_time(stream, threshold=0.85, n_pre=3) == 1.0


def test_flag_times_batch_with_per_stream_n_pre():
    streams = [np.array([0.9, 0.1]), np.array([0.1, 0.1, 0.9]), np.array([0.1])]
    t = flag_times(streams, threshold=0.5, n_pre=[1, 0, 0])
    assert t[0] == -1.0
    assert t[1] == 2.0
    assert np.isnan(t[2])
    assert flag_rate(t) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        flag_times(streams, threshold=0.5, n_pre=[1, 0])


def test_flag_time_from_cumulative_probe_stream(token_examples):
    # End-to-end with the streaming probe: the cumulative probe's per-token verdicts
    # feed straight into the flag-time extraction.
    from src.probes import PooledProbe

    exs, y = token_examples
    probe = PooledProbe(method="cumulative").fit(exs, y)
    streams = [probe.score_stream(x) for x in exs]
    t = flag_times(streams, threshold=0.5)
    finite = t[np.isfinite(t)]
    assert finite.size > 0
    # Flag times index into the streams and streams are causal per-token verdicts.
    assert ((finite >= 0) & (finite < max(len(x) for x in exs))).all()
    # Positives flag more often than negatives at this threshold.
    assert flag_rate(t[y == 1]) > flag_rate(t[y == 0])
