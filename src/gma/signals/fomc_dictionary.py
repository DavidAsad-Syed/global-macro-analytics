"""Dictionary baseline for FOMC tone: count hawkish and dovish phrases.

Why a baseline: if a word count does as well as the LLM, the LLM adds nothing. The lists are short
and hand-written from the statements' own vocabulary (in the spirit of Apel and Grimaldi, 2012),
fixed before looking at the regression results.

Score = (H - D) / (H + D) in [-1, 1], 0 when no phrase matches. Positive = hawkish.
"""

from __future__ import annotations

import re

import pandas as pd

HAWKISH = (
    "raise the target",
    "increase the target",
    "raise its target",
    "decided to raise",
    "policy firming",
    "further firming",
    "tightening",
    "inflation pressures",
    "inflation remains elevated",
    "inflation has picked up",
    "upside risks to inflation",
    "inflation risks",
    "ongoing increases",
    "reduce its holdings",
    "reducing its holdings",
    "strong pace",
    "solid pace",
    "solid rate",
    "robust",
    "labor market remains tight",
    "strengthened",
)

DOVISH = (
    "lower the target",
    "reduce the target",
    "decided to lower",
    "cut",
    "accommodative",
    "accommodation",
    "exceptionally low",
    "extended period",
    "patient",
    "downside risks",
    "weakened",
    "slowed",
    "slowing",
    "subdued",
    "deteriorat",
    "strains",
    "asset purchases",
    "purchase additional",
    "increase its holdings",
    "support the economy",
    "low levels of the federal funds rate",
)


def _count(text: str, phrases: tuple[str, ...]) -> int:
    t = text.lower()
    return sum(len(re.findall(r"\b" + re.escape(p), t)) for p in phrases)


def dictionary_score(text: str) -> float:
    h, d = _count(text, HAWKISH), _count(text, DOVISH)
    return 0.0 if h + d == 0 else (h - d) / (h + d)


def score_corpus(texts: pd.Series) -> pd.DataFrame:
    """Columns: hawkish, dovish (counts), dict_score."""
    return pd.DataFrame(
        {
            "hawkish": texts.map(lambda t: _count(t, HAWKISH)),
            "dovish": texts.map(lambda t: _count(t, DOVISH)),
            "dict_score": texts.map(dictionary_score),
        }
    )
