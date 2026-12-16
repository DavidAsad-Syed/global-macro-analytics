"""Module 1 report: daily bootstrapped US Treasury zero curves and Nelson-Siegel / Svensson factors.

Run: uv run python scripts/module1_curves.py
Writes figures to reports/figures/ and prints the key numbers.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gma.curves.bootstrap import bootstrap
from gma.curves.nelson_siegel import (
    best_fixed_lambda,
    fit_nelson_siegel,
    fit_svensson,
    ns_curve,
    svensson_curve,
)
from gma.data.fred import download_date, get_series, get_ust_par_curve

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
PROCESSED = ROOT / "data" / "processed"

# Palette: validated default slots (blue, orange) + recessive greys for text, grid, shading.
BLUE, ORANGE, TEXT, MUTED, SHADE = "#257de0", "#f47230", "#191919", "#666666", "#ececec"
plt.rcParams.update(
    {
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e5e5e5",
        "grid.linewidth": 0.6,
        "font.size": 9,
        "lines.linewidth": 1.6,
    }
)


def daily_zero_curves(par: pd.DataFrame) -> pd.DataFrame:
    """Bootstrap every day; return continuously compounded zero rates at the input maturities."""
    cache = PROCESSED / "ust_zeros.csv"
    if cache.exists():
        z = pd.read_csv(cache, index_col=0, parse_dates=True)
        z.columns = z.columns.astype(float)
        if z.index.max() >= par.index.max():
            return z
    rows = {}
    for date, row in par.iterrows():
        row = row.dropna()
        rows[date] = pd.Series(bootstrap(row.to_dict()).zero_rate(row.index.to_numpy()), row.index)
    z = pd.DataFrame(rows).T.sort_index()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    z.to_csv(cache)
    return z


def shade_recessions(ax, rec: pd.Series) -> None:
    """Grey bands for NBER recessions (FRED USREC, monthly 0/1)."""
    starts = rec.index[(rec == 1) & (rec.shift(fill_value=0) == 0)]
    ends = rec.index[(rec == 1) & (rec.shift(-1, fill_value=0) == 0)]
    for s, e in zip(starts, ends, strict=True):
        ax.axvspan(s, e + pd.offsets.MonthEnd(1), color=SHADE, lw=0, zorder=0)


def main() -> None:
    par = get_ust_par_curve().loc["2000":]
    zeros = daily_zero_curves(par)
    lam_star = best_fixed_lambda(zeros)
    ns = fit_nelson_siegel(zeros, lam_star)  # fixed lambda: interpretable factors
    ns_free = fit_nelson_siegel(zeros)  # daily lambda: best fit, unstable factors
    sv = fit_svensson(zeros)
    rec = get_series("USREC").loc["2000":]
    FIG.mkdir(parents=True, exist_ok=True)

    # --- Figure 1: the three Nelson-Siegel factors through time (small multiples, 1 series each)
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    panels = [
        ("level", "Level  (b0, long-run rate)"),
        ("slope", "Slope  (b1 = short minus long; < 0 means upward-sloping)"),
        ("curvature", "Curvature  (b2, hump in the belly)"),
    ]
    for ax, (col, title) in zip(axes, panels, strict=True):
        shade_recessions(ax, rec)
        ax.plot(ns.index, ns[col] * 100, color=BLUE)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(title, loc="left", color=TEXT)
        ax.set_ylabel("%")
    fig.suptitle(
        f"US Treasury curve: Nelson-Siegel factors, lambda fixed at {lam_star}y, daily 2000-today"
        " (grey = US recessions)",
        x=0.01,
        ha="left",
        color=TEXT,
    )
    fig.tight_layout()
    fig.savefig(FIG / "m1_ns_factors.png", dpi=150)

    # --- Figure 2: fit quality on three contrasting days
    days = ["2006-12-29", "2020-08-03", str(zeros.index.max().date())]
    labels = ["Dec 2006: flat/inverted", "Aug 2020: zero rates, steep", "Latest"]
    grid = np.linspace(1 / 12, 30, 300)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=False)
    for ax, d, lab in zip(axes, days, labels, strict=True):
        d = zeros.index[zeros.index.get_indexer([pd.Timestamp(d)], method="nearest")[0]]
        obs = zeros.loc[d].dropna()
        p, q = ns.loc[d], sv.loc[d]
        ax.plot(
            grid,
            ns_curve(grid, p.level, p.slope, p.curvature, p["lambda"]) * 100,
            color=BLUE,
            label="Nelson-Siegel",
        )
        ax.plot(
            grid,
            svensson_curve(grid, q.level, q.slope, q.curvature, q.curvature2, q.lambda1, q.lambda2)
            * 100,
            color=ORANGE,
            label="Svensson",
            ls="--",
        )
        ax.scatter(obs.index, obs * 100, s=22, color=TEXT, zorder=3, label="Bootstrapped zero")
        ax.set_title(f"{lab} ({d.date()})", loc="left", color=TEXT)
        ax.set_xlabel("maturity (years)")
    axes[0].set_ylabel("zero rate, cont. comp. (%)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "m1_curve_fits.png", dpi=150)

    # --- Numbers
    z = zeros
    proxies = {
        "level ~ 10y zero": np.corrcoef(ns.level, z[10.0])[0, 1],
        "slope ~ (3m - 10y)": np.corrcoef(ns.slope, z[0.25] - z[10.0])[0, 1],
        "curvature ~ (2*2y - 3m - 10y)": np.corrcoef(ns.curvature, 2 * z[2.0] - z[0.25] - z[10.0])[
            0, 1
        ],
    }
    print(f"FRED vintage: {download_date('DGS10')}")
    print(f"days fitted: {len(ns)}  ({ns.index.min().date()} -> {ns.index.max().date()})")
    print(f"fixed lambda (min total error): {lam_star}y")
    for name, fit in [("NS fixed lambda", ns), ("NS daily lambda", ns_free), ("Svensson", sv)]:
        r = fit.rmse * 1e4
        print(f"RMSE (bp) {name:16s}: median {r.median():.1f}, p95 {r.quantile(0.95):.1f}")
    for k, v in proxies.items():
        print(f"corr {k}: {v:.3f}")
    for n, f in [("fixed", ns), ("daily", ns_free)]:
        q = f.curvature.diff().abs().quantile(0.99) * 1e4
        print(f"99th pct daily |change| of curvature, {n} lambda: {q:.0f} bp")
    inverted = ns.slope > 0
    print(
        f"days with b1 > 0 (inverted: short > long): {inverted.mean():.1%}; "
        f"by year: {inverted.groupby(ns.index.year).mean().loc[lambda s: s > 0.2].round(2).to_dict()}"  # noqa: E501
    )
    print(ns.iloc[-1].round(4).to_dict())


if __name__ == "__main__":
    main()
