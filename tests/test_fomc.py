"""Module 3 tests: statement parsing, dictionary score, event alignment, robust OLS, LLM cache.

No network and no API call: everything runs on small fixtures.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from gma.data.fomc import parse_statement, parse_statement_links
from gma.metrics.regression import event_changes, ols_robust
from gma.signals import fomc_llm
from gma.signals.fomc_dictionary import dictionary_score

OLD_PAGE = """<html><body><div id="article">
<div class="heading col-xs-12 col-sm-8 col-md-8"><p class="article__time">January 31, 2006</p>
<p class="releaseTime">For immediate release</p></div>
<div class="col-xs-12 col-sm-8 col-md-8">
<P>The Committee decided today to raise its target by 25 basis points.
<P>Inflation pressures remain.
<P>Voting for the FOMC monetary policy action were: Alan Greenspan, Chairman.
</div><div class="col-xs-12 col-sm-4 col-md-4">sidebar</div></div></body></html>"""


def test_parse_statement_body_only_and_unclosed_p():
    text = parse_statement(OLD_PAGE)
    assert text.splitlines() == [
        "The Committee decided today to raise its target by 25 basis points.",
        "Inflation pressures remain.",
    ]  # heading, vote list and sidebar removed


def test_parse_statement_links_keeps_statements_only():
    html = (
        '<a href="/newsevents/press/monetary/20080122b.htm">Statement</a>'
        '<a href="/newsevents/pressreleases/monetary20260128a.htm">HTML</a>'
        '<a href="/newsevents/pressreleases/monetary20260128a1.htm">Implementation Note</a>'
        '<a href="/newsevents/pressreleases/monetary20260128b.htm">Statement on Longer-Run</a>'
    )
    links = parse_statement_links(html)
    assert [d.isoformat() for d in links] == ["2008-01-22", "2026-01-28"]
    assert links[min(links)].startswith("https://www.federalreserve.gov/newsevents/press/")


def test_dictionary_score_sign():
    assert dictionary_score("The Committee decided to raise the target; inflation pressures.") == 1
    assert dictionary_score("Policy stays accommodative for an extended period.") == -1
    assert dictionary_score("The weather is nice.") == 0


def test_event_changes_weekend_maps_to_next_trading_day():
    idx = pd.bdate_range("2020-03-09", periods=10)  # Mon 9 .. Fri 20 March 2020
    y = pd.Series(np.arange(10) * 0.01 + 1.0, index=idx)  # +1 bp per day
    ch = event_changes(y, [pd.Timestamp("2020-03-15")])  # Sunday -> Monday 16
    assert ch.index[0] == pd.Timestamp("2020-03-15")
    assert ch.loc["2020-03-15", "d1"] == pytest.approx(1.0)  # Fri 13 -> Mon 16
    assert ch.loc["2020-03-15", "d5"] == pytest.approx(5.0)  # Fri 13 -> Fri 20


def test_event_changes_uses_no_future_before_event():
    idx = pd.bdate_range("2024-01-01", periods=6)
    y = pd.Series([1.0, 1.0, 1.0, 2.0, 2.0, 2.0], index=idx)
    ch = event_changes(y, [idx[3]], horizons=(1,))
    assert ch.iloc[0, 0] == pytest.approx(100.0)  # the jump happens on the event day itself


def test_ols_robust_recovers_slope():
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(size=500), name="x")
    y = 2.0 + 3.0 * x + rng.normal(scale=0.5, size=500)
    res = ols_robust(y, x.to_frame(), lags=2)
    assert res.loc["x", "coef"] == pytest.approx(3.0, abs=0.1)
    assert res.loc["const", "coef"] == pytest.approx(2.0, abs=0.1)
    assert res.loc["x", "t"] > 50
    assert res.attrs["n"] == 500


def test_llm_scores_from_cache_never_call_api(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("API must not be called")

    monkeypatch.setattr(fomc_llm, "_client", boom)
    d = pd.Timestamp("2022-03-16")
    corpus = pd.DataFrame({"text": ["raise the target range"]}, index=[d])
    path = fomc_llm._cache_path(tmp_path, "m", d, corpus.text.iloc[0])
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"score": 1, "justification": "j", "quotes": ["q"]}))
    other = pd.DataFrame({"text": ["something else"]}, index=[pd.Timestamp("2022-05-04")])
    out = fomc_llm.score_corpus(pd.concat([corpus, other]), model="m", cache_dir=tmp_path)
    assert out.loc[d, "llm_score"] == 1
    assert np.isnan(out["llm_score"].iloc[1])  # not cached and allow_api=False -> NaN, no call


def test_cache_key_changes_with_prompt(monkeypatch):
    k1 = fomc_llm._key("text")
    monkeypatch.setattr(fomc_llm, "PROMPT_VERSION", "v2")
    assert fomc_llm._key("text") != k1
