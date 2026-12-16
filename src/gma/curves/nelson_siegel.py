"""Nelson-Siegel (1987) and Svensson (1994) parametric yield curves.

Nelson-Siegel writes the zero rate at maturity tau as three "factors" times fixed shapes:

    z(tau) = b0 + b1 * L1(tau/lam) + b2 * (L1(tau/lam) - exp(-tau/lam)),   L1(x) = (1 - e^-x) / x

- b0 = level: the long end, since L1 -> 0 as tau -> infinity.
- b1 = slope: z(0) = b0 + b1, so b1 = short rate minus long rate (negative = upward-sloping curve).
- b2 = curvature: a hump (b2 > 0) or a trough (b2 < 0) in the middle of the curve.
- lam = where the hump sits (the curvature loading peaks near tau = 1.79 * lam).
Svensson adds a second hump: + b3 * (L1(tau/lam2) - exp(-tau/lam2)).

How we estimate: for a FIXED lam the model is linear in the betas, so ordinary least squares
gives them exactly. We therefore search lam (and lam2) on a grid and keep the best OLS fit
("profile least squares"). There are no starting values and no local minima from a nonlinear
optimizer, and it is fast: one design matrix per grid point, reused for every day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LAMBDA_GRID = np.round(np.arange(0.25, 6.01, 0.05), 2)  # in years
SVENSSON_GRID = np.round(np.arange(0.25, 12.01, 0.25), 2)


def _hump(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the slope loading L1(x) = (1 - e^-x)/x and the curvature loading L1(x) - e^-x."""
    l1 = (1.0 - np.exp(-x)) / x
    return l1, l1 - np.exp(-x)


def ns_loadings(tau, lam: float) -> np.ndarray:
    """Design matrix (n_maturities x 3): columns = level, slope, curvature loadings."""
    tau = np.asarray(tau, dtype=float)
    slope, curv = _hump(tau / lam)
    return np.column_stack([np.ones_like(tau), slope, curv])


def svensson_loadings(tau, lam1: float, lam2: float) -> np.ndarray:
    """Nelson-Siegel loadings plus a second curvature term with its own decay lam2."""
    _, curv2 = _hump(np.asarray(tau, dtype=float) / lam2)
    return np.column_stack([ns_loadings(tau, lam1), curv2])


def ns_curve(tau, b0, b1, b2, lam):
    return ns_loadings(tau, lam) @ np.array([b0, b1, b2])


def svensson_curve(tau, b0, b1, b2, b3, lam1, lam2):
    return svensson_loadings(tau, lam1, lam2) @ np.array([b0, b1, b2, b3])


def _best_fit(zeros: np.ndarray, tau: np.ndarray, designs: list[tuple[tuple, np.ndarray]]):
    """For each day (row of `zeros`), pick the grid point with the smallest squared error.

    `designs` is a list of (lambdas, X). For each X, betas for ALL days at once = zeros @ pinv(X).T.
    Returns betas, the chosen lambdas and the root-mean-square error per day.
    """
    n_days = zeros.shape[0]
    best_sse = np.full(n_days, np.inf)
    best_beta = None
    best_lam = np.zeros((n_days, len(designs[0][0])))
    for lams, X in designs:
        beta = zeros @ np.linalg.pinv(X).T  # OLS for every day in one matrix product
        sse = np.sum((zeros - beta @ X.T) ** 2, axis=1)
        better = sse < best_sse
        if best_beta is None:
            best_beta = np.zeros_like(beta)
        best_sse[better] = sse[better]
        best_beta[better] = beta[better]
        best_lam[better] = lams
    return best_beta, best_lam, np.sqrt(best_sse / len(tau))


def fit_nelson_siegel(zeros: pd.DataFrame, lam: float | None = None) -> pd.DataFrame:
    """Fit Nelson-Siegel every day. `zeros`: rows = dates, columns = maturities in years.

    lam=None: lambda is re-estimated every day (best fit, but see below).
    lam=<float>: one lambda for all days (Diebold-Li 2006). Use this to READ the factors:
    with a free daily lambda, the slope and curvature loadings change shape from day to day,
    so b1 and b2 trade off against each other and the curvature series jumps around.
    Fixing lambda fixes the meaning of each factor, so their time series are comparable.

    Days with a missing maturity (e.g. no 1-month bill before Aug 2001) are fitted on the
    maturities they have: we group days by their pattern of available columns.
    """
    grid = LAMBDA_GRID if lam is None else np.array([lam])
    return _fit_by_pattern(zeros, "ns", grid)


def best_fixed_lambda(zeros: pd.DataFrame) -> float:
    """The single lambda minimizing the total squared error over all days (grid search)."""
    total_sse = [
        (fit_nelson_siegel(zeros, lam)["rmse"] ** 2 * zeros.notna().sum(axis=1)).sum()
        for lam in LAMBDA_GRID
    ]
    return float(LAMBDA_GRID[int(np.argmin(total_sse))])


def fit_svensson(zeros: pd.DataFrame) -> pd.DataFrame:
    """Fit Svensson every day (lam2 > lam1, so the two humps cannot swap roles)."""
    return _fit_by_pattern(zeros, "svensson")


def _fit_by_pattern(zeros: pd.DataFrame, model: str, grid=LAMBDA_GRID) -> pd.DataFrame:
    pieces = []
    mask = zeros.notna()
    for pattern, rows in zeros.groupby(mask.apply(tuple, axis=1)):
        cols = zeros.columns[list(pattern)]
        tau = cols.to_numpy(dtype=float)
        if model == "ns":
            designs = [((lam,), ns_loadings(tau, lam)) for lam in grid]
            names = ["level", "slope", "curvature"]
            lam_names = ["lambda"]
        else:
            designs = [
                ((l1, l2), svensson_loadings(tau, l1, l2))
                for l1 in SVENSSON_GRID
                for l2 in SVENSSON_GRID
                if l2 > l1
            ]
            names = ["level", "slope", "curvature", "curvature2"]
            lam_names = ["lambda1", "lambda2"]
        beta, lam, rmse = _best_fit(rows[cols].to_numpy(), tau, designs)
        out = pd.DataFrame(
            np.column_stack([beta, lam, rmse]),
            index=rows.index,
            columns=names + lam_names + ["rmse"],
        )
        pieces.append(out)
    return pd.concat(pieces).sort_index()
