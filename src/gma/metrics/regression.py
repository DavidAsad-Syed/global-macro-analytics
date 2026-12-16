"""Event-study helpers: yield changes around announcement dates, and OLS with robust t-stats.

Timing: DGS2 is an end-of-day yield (Treasury constant-maturity, ~3:30 pm New York) and FOMC
statements come out at 2:00 pm (2:15 pm before 2013), so the release falls inside day 0.
- day-0 change   = y(event day) - y(previous trading day)
- 5-day change   = y(4 trading days after event day) - y(previous trading day)
A statement released on a weekend or holiday (e.g. Sunday 15 March 2020) is mapped to the
next trading day. All changes are in basis points.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def event_changes(y: pd.Series, dates, horizons=(1, 5)) -> pd.DataFrame:
    """Columns d{h} = yield change in bp over h trading days starting at the event day."""
    y = y.dropna().sort_index()
    idx = y.index
    out = {}
    for d in pd.DatetimeIndex(dates):
        i = idx.searchsorted(d)  # first trading day >= d
        if i == 0 or i >= len(idx):
            continue
        row = {}
        for h in horizons:
            j = i + h - 1
            row[f"d{h}"] = (y.iloc[j] - y.iloc[i - 1]) * 100 if j < len(idx) else np.nan
        out[d] = row
    return pd.DataFrame.from_dict(out, orient="index")


def ols_robust(y: pd.Series, X: pd.DataFrame, lags: int = 0) -> pd.DataFrame:
    """OLS with an intercept; Newey-West standard errors (lags=0 gives White HC0).

    Returns a table with coef, se, t, plus attributes r2 and n.
    """
    df = pd.concat([y.rename("_y"), X], axis=1).dropna()
    yv = df.pop("_y").to_numpy(float)
    Xv = np.column_stack([np.ones(len(df)), df.to_numpy(float)])
    n, k = Xv.shape
    XtX_inv = np.linalg.inv(Xv.T @ Xv)
    beta = XtX_inv @ Xv.T @ yv
    e = yv - Xv @ beta
    u = Xv * e[:, None]
    S = u.T @ u
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)  # Bartlett kernel
        G = u[L:].T @ u[:-L]
        S += w * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv * n / (n - k)  # small-sample correction
    se = np.sqrt(np.diag(cov))
    res = pd.DataFrame({"coef": beta, "se": se, "t": beta / se}, index=["const", *df.columns])
    res.attrs["r2"] = 1 - (e @ e) / ((yv - yv.mean()) @ (yv - yv.mean()))
    res.attrs["n"] = n
    return res
