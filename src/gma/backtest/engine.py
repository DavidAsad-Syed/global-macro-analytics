"""Vectorised monthly backtest with a one-period lag and transaction costs.

The one rule that prevents look-ahead bias: weights decided at month end t earn the return of
month t+1. In code: pnl_{t+1} = sum_i w_{i,t} * r_{i,t+1}, i.e. weights.shift(1) * returns.

Simplifications (stated): weights are rebalanced to target every month, and we ignore the drift
of weights within the month. Costs are charged on turnover = sum_i |w_{i,t} - w_{i,t-1}|, in
basis points of the traded notional, at the moment of the trade.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class BacktestResult:
    gross: pd.Series  # monthly return before costs
    net: pd.Series  # monthly return after costs
    turnover: pd.Series  # notional traded to set up each month's position (1.0 = 100%)
    weights: pd.DataFrame  # weights decided at each month end


def run_backtest(
    weights: pd.DataFrame, returns: pd.DataFrame, cost_bp: float = 0.0
) -> BacktestResult:
    """Apply weights decided at t to returns of t+1, net of `cost_bp` per unit of turnover."""
    weights = weights.reindex(returns.index).fillna(0.0)
    held = weights.shift(1)  # what we hold during month t+1 was decided at t
    gross = (held * returns.fillna(0.0)).sum(axis=1, min_count=1)
    traded = weights.diff().abs().sum(axis=1)
    traded.iloc[0] = weights.iloc[0].abs().sum()  # first trade builds the whole position
    # The trade decided at t sets up the position held in month t+1: book its cost there,
    # so turnover, gross and net returns of a month line up.
    turnover = traded.shift(1).fillna(0.0)
    net = gross - turnover * cost_bp * 1e-4
    start = held.abs().sum(axis=1).gt(0).idxmax()  # first month with a position
    return BacktestResult(gross.loc[start:], net.loc[start:], turnover.loc[start:], weights)
