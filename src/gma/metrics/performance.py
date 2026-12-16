"""Performance and risk metrics for a series of periodic (here monthly) returns.

The returns are EXCESS returns (long/short, funded), so the Sharpe ratio needs no risk-free rate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 12


def wealth(r: pd.Series) -> pd.Series:
    """Compounded value of 1 invested."""
    return (1.0 + r).cumprod()


def drawdown(r: pd.Series) -> pd.Series:
    """Loss from the running peak of wealth (0 at a new high, negative otherwise)."""
    w = wealth(r)
    return w / w.cummax() - 1.0


def ann_return(r: pd.Series, k: int = PERIODS_PER_YEAR) -> float:
    """Compound annual growth rate (what you actually earn per year)."""
    return float(wealth(r).iloc[-1] ** (k / len(r)) - 1.0)


def ann_vol(r: pd.Series, k: int = PERIODS_PER_YEAR) -> float:
    return float(r.std(ddof=1) * np.sqrt(k))


def sharpe(r: pd.Series, k: int = PERIODS_PER_YEAR) -> float:
    """Mean over standard deviation, annualised by sqrt(k) (returns assumed independent)."""
    return float(r.mean() / r.std(ddof=1) * np.sqrt(k))


def sortino(r: pd.Series, k: int = PERIODS_PER_YEAR) -> float:
    """Like Sharpe but only downside moves count as risk: sqrt(mean(min(r, 0)^2))."""
    downside = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))
    return float(r.mean() / downside * np.sqrt(k))


def max_drawdown(r: pd.Series) -> float:
    return float(drawdown(r).min())


def calmar(r: pd.Series, k: int = PERIODS_PER_YEAR) -> float:
    """Annual return per unit of worst drawdown."""
    return ann_return(r, k) / abs(max_drawdown(r))


def var_cvar(r: pd.Series, level: float = 0.95) -> tuple[float, float]:
    """Historical VaR and CVaR (expected shortfall) as positive losses.

    VaR: the loss exceeded in (1 - level) of periods. CVaR: the average loss in those periods,
    which also sees how bad the tail is beyond the VaR.
    """
    q = r.quantile(1.0 - level)
    return float(-q), float(-r[r <= q].mean())


def summary(r: pd.Series, turnover: pd.Series | None = None) -> dict[str, float]:
    var, cvar = var_cvar(r)
    out = {
        "ann_return": ann_return(r),
        "ann_vol": ann_vol(r),
        "sharpe": sharpe(r),
        "sortino": sortino(r),
        "calmar": calmar(r),
        "max_drawdown": max_drawdown(r),
        "var95_monthly": var,
        "cvar95_monthly": cvar,
        "skew": float(r.skew()),
    }
    if turnover is not None:
        out["turnover_per_year"] = float(turnover.mean() * PERIODS_PER_YEAR)
    return out


def rolling_sharpe(r: pd.Series, window: int = 36, k: int = PERIODS_PER_YEAR) -> pd.Series:
    return r.rolling(window).mean() / r.rolling(window).std() * np.sqrt(k)
