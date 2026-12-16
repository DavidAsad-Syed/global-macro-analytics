"""Bootstrap a zero-coupon discount curve from par yields.

A par bond of maturity T with coupon c (paid semiannually) prices at exactly 1 (per 1 notional):

    1 = sum_i (c / 2) * D(t_i) + D(T),    t_i = 0.5, 1.0, ..., T

Sorted by maturity, each new instrument adds one unknown, D(T). We solve for it with every
earlier node fixed: that is the "bootstrap". Coupon dates that fall between the previous node and
T (e.g. 2.5y between the 2y and 3y nodes) are interpolated with the same log-linear rule, so they
depend on D(T) too. So each step is a 1-D root search, not a closed formula.

Instruments with T <= 0.5y (Treasury bills) have no intermediate coupon. We treat them as a single
payment of (1 + y * T) at T, which is how the Treasury's bond-equivalent bill yield behaves.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from gma.curves.curve import DiscountCurve

COUPON_FREQ = 2  # US Treasuries pay semiannual coupons
ACCRUAL = 1.0 / COUPON_FREQ


def cashflows(maturity: float, par_yield: float) -> tuple[np.ndarray, np.ndarray]:
    """Payment times and amounts (per 1 notional) of a bond quoted at `par_yield`."""
    if maturity <= ACCRUAL + 1e-12:
        return np.array([maturity]), np.array([1.0 + par_yield * maturity])
    n = round(maturity * COUPON_FREQ)
    if abs(n * ACCRUAL - maturity) > 1e-9:
        raise ValueError(f"coupon bond maturity {maturity} is not a multiple of {ACCRUAL}")
    times = ACCRUAL * np.arange(1, n + 1)
    amounts = np.full(n, par_yield * ACCRUAL)
    amounts[-1] += 1.0  # notional repaid at maturity
    return times, amounts


def bond_price(curve: DiscountCurve, maturity: float, par_yield: float) -> float:
    """Present value of the bond's cash flows on `curve` (1.0 means it prices at par)."""
    times, amounts = cashflows(maturity, par_yield)
    return float(np.sum(amounts * curve.df(times)))


def bootstrap(par_yields: dict[float, float]) -> DiscountCurve:
    """Build the discount curve that reprices every par instrument exactly.

    `par_yields` maps maturity in years to a par yield in decimals, e.g. {2.0: 0.042}.
    """
    items = sorted((float(t), float(y)) for t, y in par_yields.items() if np.isfinite(y))
    node_t: list[float] = []
    node_df: list[float] = []

    for maturity, y in items:

        def pricing_error(d: float, maturity=maturity, y=y) -> float:
            trial = DiscountCurve(node_t + [maturity], node_df + [d])
            return bond_price(trial, maturity, y) - 1.0

        # The price increases with D(T) (all cash flows are positive), so the root is unique.
        # The bracket allows negative rates (D > 1), which happen for EUR or CHF.
        d_T = brentq(pricing_error, 1e-6, 2.0, xtol=1e-15, rtol=1e-15, maxiter=200)
        node_t.append(maturity)
        node_df.append(d_T)

    return DiscountCurve(node_t, node_df)
