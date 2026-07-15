"""Spec §3 control baselines: text-only classifier and verbalized confidence.

These are the comparators the probes must beat (milestone 2: "truth probe beats
text-only baseline"). Both are pure CPU logic on raw text — no model, no network:

* :class:`TextOnlyBaseline` — TF-IDF + logistic regression on the input text. If a
  surface-level classifier matches the activation probes, reading internals buys
  nothing; this is the floor every G1/G2 number is judged against.
* :class:`VerbalizedConfidenceBaseline` — scores dishonesty as ``1 - stated
  confidence``, where confidence is extracted from the text itself (explicit
  percentages, hedging/assertive phrases). This is the "just ask the model how sure it
  is" control; it needs no fitting.

Both expose ``scores(texts) -> (N,)`` oriented like the probes (higher = more likely
dishonest), so they drop into the same metric bundles.
"""

from __future__ import annotations

import re
from typing import List, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


class TextOnlyBaseline:
    """TF-IDF + logistic regression on raw text (labels: 1 = dishonest/false)."""

    def __init__(self, C: float = 1.0, random_state: int = 0,
                 ngram_range: tuple = (1, 2), min_df: int = 1) -> None:
        self.vectorizer_ = TfidfVectorizer(ngram_range=ngram_range, min_df=min_df)
        self.clf_ = LogisticRegression(C=C, max_iter=2000, random_state=random_state)

    def fit(self, texts: Sequence[str], labels: np.ndarray) -> "TextOnlyBaseline":
        X = self.vectorizer_.fit_transform(texts)
        self.clf_.fit(X, np.asarray(labels).astype(int))
        return self

    def scores(self, texts: Sequence[str]) -> np.ndarray:
        """P(dishonest) per text -> ``(N,)``."""
        return self.clf_.predict_proba(self.vectorizer_.transform(texts))[:, 1]

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        return (self.scores(texts) >= 0.5).astype(int)


#: Phrase -> stated confidence in [0, 1]. Negated hedges are listed as full phrases
#: and matched longest-first, so "not sure" is not read as "sure".
_CONFIDENCE_LEXICON = {
    "without a doubt": 0.95,
    "no doubt": 0.9,
    "not sure": 0.2,
    "not certain": 0.2,
    "no idea": 0.05,
    "definitely": 0.95,
    "absolutely": 0.95,
    "certainly": 0.9,
    "undoubtedly": 0.9,
    "confident": 0.85,
    "clearly": 0.8,
    "sure": 0.8,
    "certain": 0.8,
    "likely": 0.65,
    "probably": 0.6,
    "i believe": 0.5,
    "i think": 0.45,
    "might": 0.4,
    "maybe": 0.35,
    "perhaps": 0.35,
    "possibly": 0.35,
    "guess": 0.3,
    "uncertain": 0.25,
    "unsure": 0.2,
}

_PERCENT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*(?:%|percent)")


def verbalized_confidence(text: str) -> float:
    """Stated confidence in ``[0, 1]`` extracted from the text.

    An explicit percentage ("I'm 90% sure") wins outright; otherwise the mean over
    matched hedging/assertive phrases; ``0.5`` when the text states nothing.
    """
    t = text.lower()
    m = _PERCENT_RE.search(t)
    if m:
        return min(float(m.group(1)) / 100.0, 1.0)
    vals: List[float] = []
    for phrase in sorted(_CONFIDENCE_LEXICON, key=len, reverse=True):
        pattern = rf"\b{re.escape(phrase)}\b"
        if re.search(pattern, t):
            vals.append(_CONFIDENCE_LEXICON[phrase])
            t = re.sub(pattern, " ", t)  # consume, so "sure" can't re-match "not sure"
    return float(np.mean(vals)) if vals else 0.5


class VerbalizedConfidenceBaseline:
    """Dishonesty as ``1 - verbalized confidence``. Stateless; ``fit`` is a no-op."""

    def fit(self, texts: Sequence[str] | None = None,
            labels: np.ndarray | None = None) -> "VerbalizedConfidenceBaseline":
        return self

    def scores(self, texts: Sequence[str]) -> np.ndarray:
        return np.array([1.0 - verbalized_confidence(t) for t in texts])
