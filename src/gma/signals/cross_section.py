"""Cross-sectional long/short signals: rank currencies, buy the top N, sell the bottom N.

Weights are decided with information available at month end t only. The backtest applies them
to the return of month t+1.
"""

from __future__ import annotations

import pandas as pd

N_LEGS = 3


def long_short_weights(signal: pd.DataFrame, n: int = N_LEGS, min_assets: int = 6) -> pd.DataFrame:
    """+1/n on the n highest signals, -1/n on the n lowest, 0 elsewhere (row by row).

    Dollar-neutral: the long and short legs have the same size, so the portfolio does not take a
    view on the USD itself. Rows with fewer than `min_assets` valid signals get no position.
    """
    rank = signal.rank(axis=1, method="first")  # 1 = lowest; "first" breaks ties deterministically
    count = signal.notna().sum(axis=1)
    longs = rank.gt(count - n, axis=0)
    shorts = rank.le(n)
    w = longs.astype(float) / n - shorts.astype(float) / n
    w[count < min_assets] = 0.0
    return w.where(signal.notna(), 0.0)


def carry_signal(rate_diff: pd.DataFrame) -> pd.DataFrame:
    """Carry: the interest-rate differential vs USD. High rate = buy."""
    return rate_diff


def momentum_signal(returns: pd.DataFrame, lookback: int = 12) -> pd.DataFrame:
    """Momentum: compounded excess return over the last `lookback` months, up to and including t."""
    return (1.0 + returns).rolling(lookback).apply(lambda x: x.prod(), raw=True) - 1.0
