"""Vanilla interest-rate swap: fixed leg against floating leg, single-curve.

Conventions (stated once, deliberately simple):
- Fixed leg pays K * accrual * notional on a semiannual schedule (accrual 0.5).
- Floating leg, single-curve: each coupon resets to the forward rate implied by the SAME curve
  used to discount. Its value telescopes:
      sum_i (D(t_{i-1}) / D(t_i) - 1) * D(t_i) = D(0) - D(T) = 1 - D(T)   (per 1 notional)
  i.e. a floating-rate note is worth par, so the float leg = par minus the discounted notional.
- "Payer" = pay fixed, receive floating. Payer PV = N * [(1 - D(T)) - K * A], with the
  annuity A = sum_i accrual_i * D(t_i) (the PV of receiving 1 per year on the fixed schedule).

Simplification to say out loud: real USD swaps are discounted on the SOFR curve. We use the
Treasury curve, so our par swap rate equals the Treasury par yield (no swap spread).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gma.curves.curve import DiscountCurve

ACCRUAL = 0.5  # semiannual fixed leg


@dataclass(frozen=True)
class Swap:
    maturity: float  # years, multiple of ACCRUAL
    fixed_rate: float  # decimal, e.g. 0.045
    notional: float = 1.0
    payer: bool = True  # True = pay fixed / receive float

    def fixed_times(self) -> np.ndarray:
        n = round(self.maturity / ACCRUAL)
        if abs(n * ACCRUAL - self.maturity) > 1e-9:
            raise ValueError(f"maturity {self.maturity} is not a multiple of {ACCRUAL}")
        return ACCRUAL * np.arange(1, n + 1)


def annuity(curve: DiscountCurve, swap: Swap) -> float:
    """PV of 1 per year paid on the fixed schedule: sum of accrual * D(t_i)."""
    return float(np.sum(ACCRUAL * curve.df(swap.fixed_times())))


def pv(curve: DiscountCurve, swap: Swap) -> float:
    """Present value to the holder (payer or receiver)."""
    float_leg = 1.0 - float(curve.df(swap.maturity))
    fixed_leg = swap.fixed_rate * annuity(curve, swap)
    sign = 1.0 if swap.payer else -1.0
    return sign * swap.notional * (float_leg - fixed_leg)


def par_rate(curve: DiscountCurve, maturity: float) -> float:
    """The fixed rate K that makes the swap worth 0 today: K = (1 - D(T)) / A.

    Why it is worth 0: at inception nobody pays anybody, so both legs must have equal value.
    """
    s = Swap(maturity, 0.0)
    return (1.0 - float(curve.df(maturity))) / annuity(curve, s)


def dv01(curve: DiscountCurve, swap: Swap) -> float:
    """Analytic DV01: PV change for a +1bp parallel shift of continuously compounded zero rates.

    With D(t) = exp(-z(t) t), a shift h gives dD/dh = -t D(t). Differentiating the payer PV:
        dPV/dh = N * [ T D(T) + K * sum_i accrual * t_i D(t_i) ]
    Positive for a payer: rates up -> the float leg we receive is worth more relative to fixed.
    We return the first-order (linear) change for 1bp: dPV/dh * 1e-4.
    """
    t = swap.fixed_times()
    deriv = swap.maturity * float(curve.df(swap.maturity)) + swap.fixed_rate * float(
        np.sum(ACCRUAL * t * curve.df(t))
    )
    sign = 1.0 if swap.payer else -1.0
    return sign * swap.notional * deriv * 1e-4


def dv01_fd(curve: DiscountCurve, swap: Swap, bp: float = 1.0) -> float:
    """DV01 by central finite difference: (PV(+bp) - PV(-bp)) / 2, scaled to 1bp.

    Central differences cancel the convexity (second-order) term, so this matches the
    analytic first-order DV01 up to O(bp^2).
    """
    up, down = pv(curve.shifted(bp), swap), pv(curve.shifted(-bp), swap)
    return (up - down) / (2.0 * bp)


def key_rate_dv01s(curve: DiscountCurve, swap: Swap, bp: float = 1.0) -> dict[float, float]:
    """DV01 to each curve node separately (central differences). Sums to the parallel DV01.

    Tells WHERE on the curve the risk sits: a 10y swap is mostly exposed to the 7y and 10y
    nodes, which tells a trader which bonds or swaps to use as a hedge.
    """
    out = {}
    for k, t in enumerate(curve.times[1:]):
        up = pv(curve.node_bumped(k, bp), swap)
        down = pv(curve.node_bumped(k, -bp), swap)
        out[float(t)] = (up - down) / (2.0 * bp)
    return out
