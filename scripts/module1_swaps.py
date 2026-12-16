"""Module 1 report: swap pricing and risk on the latest bootstrapped Treasury curve.

Run: uv run python scripts/module1_swaps.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gma.curves.bootstrap import bootstrap
from gma.data.fred import get_ust_par_curve
from gma.swaps.swap import Swap, dv01, dv01_fd, key_rate_dv01s, par_rate, pv

FIG = Path(__file__).resolve().parents[1] / "reports" / "figures"
BLUE, TEXT, MUTED = "#257de0", "#191919", "#666666"
NOTIONAL = 10_000_000  # $10mm, a standard ticket size


def main() -> None:
    par = get_ust_par_curve().dropna()
    today = par.index[-1]
    curve = bootstrap(par.iloc[-1].to_dict())

    print(f"Curve date: {today.date()}   notional ${NOTIONAL:,.0f}, payer (pay fixed)")
    print(f"{'T':>4} {'par rate':>9} {'DV01 analytic':>14} {'DV01 fin.diff':>14} {'diff':>9}")
    for T in [2, 5, 10, 30]:
        s = Swap(T, par_rate(curve, T), NOTIONAL)
        a, f = dv01(curve, s), dv01_fd(curve, s)
        print(f"{T:>4} {s.fixed_rate:9.4%} {a:14,.2f} {f:14,.2f} {a - f:9.2e}")

    # Off-market swap: a 10y payer struck at the 10y par rate one year earlier.
    year_ago = par.index[par.index.get_indexer([today - np.timedelta64(365, "D")], "nearest")[0]]
    k_old = par_rate(bootstrap(par.loc[year_ago].to_dict()), 10)
    s_old = Swap(10, k_old, NOTIONAL)
    print(
        f"\n10y payer struck {k_old:.4%} on {year_ago.date()} (ignoring the year of ageing): "
        f"PV today = ${pv(curve, s_old):,.0f}  (par today {par_rate(curve, 10):.4%})"
    )

    # Key-rate DV01 profile for three swaps (small multiples, one hue).
    tenors = [2, 10, 30]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=False)
    for ax, T in zip(axes, tenors, strict=True):
        krd = key_rate_dv01s(curve, Swap(T, par_rate(curve, T), NOTIONAL))
        labels = [f"{t:g}" if t >= 1 else f"{round(t * 12)}m" for t in krd]
        ax.bar(labels, list(krd.values()), color=BLUE, width=0.7)
        ax.set_title(f"{T}y payer swap: DV01 ${sum(krd.values()):,.0f}", loc="left", color=TEXT)
        ax.set_xlabel("curve node (years)")
        ax.tick_params(axis="x", labelsize=7, colors=MUTED)
        ax.tick_params(axis="y", colors=MUTED)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0, color=MUTED, lw=0.8)
    axes[0].set_ylabel("$ per 1bp, per node")
    fig.suptitle(
        f"Key-rate DV01s, $10mm notional, Treasury curve of {today.date()}",
        x=0.01,
        ha="left",
        color=TEXT,
    )
    fig.tight_layout()
    fig.savefig(FIG / "m1_key_rate_dv01.png", dpi=150)
    for T in tenors:
        krd = key_rate_dv01s(curve, Swap(T, par_rate(curve, T), NOTIONAL))
        top = sorted(krd.items(), key=lambda kv: -abs(kv[1]))[:2]
        print(f"{T}y swap: largest key rates {[(f'{t:g}y', round(v)) for t, v in top]}")


if __name__ == "__main__":
    main()
