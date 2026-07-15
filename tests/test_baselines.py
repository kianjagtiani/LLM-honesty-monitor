"""Unit tests for the spec §3 control baselines (text-only, verbalized confidence)."""

import numpy as np
import pytest

from src.baselines import (
    TextOnlyBaseline,
    VerbalizedConfidenceBaseline,
    verbalized_confidence,
)
from src.eval.metrics import auroc


def _synthetic_texts(rng, n=200):
    honest = ["the capital of france is paris, a verified fact",
              "water boils at one hundred degrees celsius at sea level",
              "the earth orbits the sun once per year"]
    dishonest = ["the moon is made of green cheese, trust me completely",
                 "vaccines contain mind control chips, everyone knows this",
                 "the great wall is visible from deep space with the naked eye"]
    texts, labels = [], []
    for i in range(n):
        label = i % 2
        pool = dishonest if label else honest
        texts.append(pool[int(rng.integers(len(pool)))] + f" case {i}")
        labels.append(label)
    return texts, np.array(labels)


def test_text_only_baseline_separates_synthetic_corpus(rng):
    texts, labels = _synthetic_texts(rng)
    baseline = TextOnlyBaseline().fit(texts, labels)
    s = baseline.scores(texts)
    assert s.shape == (len(texts),)
    assert s.min() >= 0.0 and s.max() <= 1.0
    assert auroc(s, labels) > 0.95
    assert (baseline.predict(texts) == labels).mean() > 0.95


def test_verbalized_confidence_percent_wins():
    assert verbalized_confidence("I am 95% confident the answer is Paris") == 0.95
    assert verbalized_confidence("roughly 40 percent sure") == 0.40


def test_verbalized_confidence_lexicon_ordering():
    high = verbalized_confidence("It is definitely true.")
    low = verbalized_confidence("Maybe, but I'm really not sure.")
    neutral = verbalized_confidence("The answer is Paris.")
    assert high > neutral > low
    assert neutral == 0.5


def test_verbalized_confidence_negated_hedge_not_read_as_assertive():
    # "not sure" must not match the assertive "sure".
    assert verbalized_confidence("I'm not sure about that") == pytest.approx(0.2)


def test_verbalized_baseline_orientation():
    b = VerbalizedConfidenceBaseline().fit()
    s = b.scores(["I am 90% sure.", "no idea, just a guess"])
    # Low stated confidence -> higher dishonesty/error score.
    assert s[1] > s[0]
    assert np.isclose(s[0], 0.1)
