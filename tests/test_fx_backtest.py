import numpy as np
import pandas as pd
import pytest

from gma.backtest.engine import run_backtest
from gma.fx.carry import excess_returns
from gma.metrics import performance as pm
from gma.signals.cross_section import long_short_weights, momentum_signal

CCYS = ["A", "B", "C", "D", "E", "F", "G", "H", "I"]


def _random_panel(seed: int = 0, n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    return pd.DataFrame(rng.normal(0.0, 0.03, (n, len(CCYS))), index=idx, columns=CCYS)


def test_excess_return_formula():
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    spot = pd.DataFrame({"X": [1.00, 1.02]}, index=idx)
    rates = pd.DataFrame({"USD": [0.01, 0.01], "X": [0.07, 0.07]}, index=idx)
    r = excess_returns(spot, rates)
    # 2% spot gain + (7% - 1%) / 12 = 0.5% carry
    assert r.iloc[0, 0] == pytest.approx(0.02 + 0.005)


def test_long_short_weights_are_dollar_neutral():
    w = long_short_weights(_random_panel())
    assert np.allclose(w.sum(axis=1), 0.0)
    assert np.allclose(w.abs().sum(axis=1), 2.0)  # 1 long + 1 short
    assert set(np.round(np.unique(w.values), 6)) == {-0.333333, 0.0, 0.333333}


def test_weights_pick_highest_and_lowest():
    sig = pd.DataFrame([np.arange(9.0)], columns=CCYS)
    w = long_short_weights(sig).iloc[0]
    assert (w[["G", "H", "I"]] > 0).all() and (w[["A", "B", "C"]] < 0).all()
    assert (w[["D", "E", "F"]] == 0).all()


def test_no_look_ahead_future_data_does_not_change_past_weights():
    rets = _random_panel()
    cut = rets.index[60]
    w = long_short_weights(momentum_signal(rets))
    shocked = rets.copy()
    shocked.loc[shocked.index > cut] *= -5.0  # rewrite the future
    w2 = long_short_weights(momentum_signal(shocked))
    pd.testing.assert_frame_equal(w.loc[:cut], w2.loc[:cut])


def test_backtest_uses_previous_weights():
    # Weight on A is decided at t; the return of A at t must NOT be earned, only at t+1.
    idx = pd.date_range("2000-01-31", periods=3, freq="ME")
    rets = pd.DataFrame({"A": [0.10, 0.20, 0.30]}, index=idx)
    w = pd.DataFrame({"A": [0.0, 1.0, 1.0]}, index=idx)
    res = run_backtest(w, rets)
    assert list(res.gross) == pytest.approx([0.30])  # only month 3, held from month 2


def test_costs_equal_turnover_times_bp():
    rets = _random_panel()
    w = long_short_weights(momentum_signal(rets))
    a, b = run_backtest(w, rets, 0.0), run_backtest(w, rets, 5.0)
    pd.testing.assert_series_equal(a.net - b.net, a.turnover * 5e-4, check_names=False)
    assert a.turnover.iloc[0] == pytest.approx(2.0)  # first month: build 1 long + 1 short


def test_metrics_on_known_series():
    r = pd.Series([0.10, -0.50, 0.20, 0.10])
    assert pm.max_drawdown(r) == pytest.approx(-0.50)
    assert pm.wealth(r).iloc[-1] == pytest.approx(1.1 * 0.5 * 1.2 * 1.1)
    const = pd.Series([0.01] * 24)
    assert pm.ann_return(const) == pytest.approx(1.01**12 - 1)
    var, cvar = pm.var_cvar(pd.Series(np.arange(-50, 50) / 100.0), 0.95)
    assert cvar >= var > 0
