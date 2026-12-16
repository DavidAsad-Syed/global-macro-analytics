"""Discount curve with log-linear interpolation of discount factors.

Conventions (kept deliberately simple, and stated once here):
- Time t is in years from today (tenor-based, e.g. 2y = 2.0). No calendar, no settlement lag.
- Zero rates are continuously compounded: D(t) = exp(-z(t) * t).

Why log-linear on D: between two nodes, log D is a straight line, so the instantaneous forward
rate is constant on that interval ("piecewise-flat forwards"). D stays positive, and decreasing as
long as forwards are positive. Unlike a cubic spline it never oscillates between nodes.
Beyond the last node we keep the last forward rate flat (natural extension of the same idea).
"""

from __future__ import annotations

import numpy as np


class DiscountCurve:
    def __init__(self, times, dfs):
        times = np.asarray(times, dtype=float)
        dfs = np.asarray(dfs, dtype=float)
        if times[0] != 0.0:  # D(0) = 1 by definition: a dollar today is worth a dollar
            times = np.concatenate([[0.0], times])
            dfs = np.concatenate([[1.0], dfs])
        if np.any(np.diff(times) <= 0):
            raise ValueError("curve times must be strictly increasing")
        if np.any(dfs <= 0):
            raise ValueError("discount factors must be positive")
        self.times = times
        self.log_dfs = np.log(dfs)

    def df(self, t):
        """Discount factor D(t): log-linear interpolation, flat forward after the last node."""
        t = np.asarray(t, dtype=float)
        out = np.interp(t, self.times, self.log_dfs)  # linear interpolation of log D
        # np.interp clamps beyond the last node; replace that by flat-forward extrapolation
        last_fwd = -(self.log_dfs[-1] - self.log_dfs[-2]) / (self.times[-1] - self.times[-2])
        beyond = t > self.times[-1]
        out = np.where(beyond, self.log_dfs[-1] - last_fwd * (t - self.times[-1]), out)
        return np.exp(out)

    def zero_rate(self, t):
        """Continuously compounded zero rate z(t) = -ln D(t) / t."""
        t = np.asarray(t, dtype=float)
        return -np.log(self.df(t)) / t

    def forward_rate(self, t1, t2):
        """Continuously compounded forward rate between t1 and t2 (implied by today's curve)."""
        return np.log(self.df(t1) / self.df(t2)) / (np.asarray(t2) - np.asarray(t1))

    def shifted(self, bp: float) -> DiscountCurve:
        """Parallel shift of all zero rates by `bp` basis points (used for DV01).

        Because log D is linear between nodes, shifting every node's zero rate by h shifts the
        zero rate by exactly h at EVERY maturity, not only at the nodes.
        """
        t = self.times[1:]
        return DiscountCurve(t, np.exp(self.log_dfs[1:] - bp * 1e-4 * t))

    def node_bumped(self, node: int, bp: float) -> DiscountCurve:
        """Bump the zero rate of ONE node (index among the user nodes) by `bp` (key-rate bump).

        With log-linear interpolation the bump fades linearly to zero at the neighbouring
        nodes (a "tent"). The tents of all nodes add up to a parallel shift, so the key-rate
        DV01s sum exactly to the parallel DV01.
        """
        t = self.times[1:]
        log_dfs = self.log_dfs[1:].copy()
        log_dfs[node] -= bp * 1e-4 * t[node]
        return DiscountCurve(t, np.exp(log_dfs))
