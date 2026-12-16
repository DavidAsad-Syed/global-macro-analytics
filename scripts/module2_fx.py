"""Module 2 report: G10 FX carry, momentum and 50/50 blend, monthly, 1999-today.

Run: uv run python scripts/module2_fx.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from gma.backtest.engine import run_backtest
from gma.data.fred import download_date
from gma.data.fx import monthly_rates, monthly_spot
from gma.fx.carry import excess_returns, rate_differential
from gma.metrics import performance as pm
from gma.signals.cross_section import carry_signal, long_short_weights, momentum_signal

FIG = Path(__file__).resolve().parents[1] / "reports" / "figures"
BLUE, ORANGE, AQUA, TEXT, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
COLORS = {"Carry": BLUE, "Momentum": ORANGE, "Blend 50/50": AQUA}
BASE_COST_BP = 3.0
CRASHES = {
    "2008 crisis (Aug-Dec 2008)": ("2008-08", "2008-12"),
    "SNB drops CHF floor (Jan 2015)": ("2015-01", "2015-01"),
    "Covid (Feb-Mar 2020)": ("2020-02", "2020-03"),
}
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e5e5e5",
        "grid.linewidth": 0.6,
        "font.size": 9,
        "lines.linewidth": 1.6,
        "axes.edgecolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)


def main() -> None:
    spot, rates = monthly_spot(), monthly_rates()
    rets = excess_returns(spot, rates)
    diff = rate_differential(rates).reindex(rets.index).ffill(limit=2)

    w_carry = long_short_weights(carry_signal(diff))
    w_mom = long_short_weights(momentum_signal(rets))
    weights = {"Carry": w_carry, "Momentum": w_mom, "Blend 50/50": 0.5 * w_carry + 0.5 * w_mom}

    # Common sample: from the first month momentum has a position (needs 12 months of history).
    results = {k: run_backtest(w, rets, BASE_COST_BP) for k, w in weights.items()}
    start = results["Momentum"].net.index[0]
    net = pd.DataFrame({k: r.net.loc[start:] for k, r in results.items()})
    turn = pd.DataFrame({k: r.turnover.loc[start:] for k, r in results.items()})

    print(
        f"FRED vintage {download_date('DEXUSEU')[:10]}; sample {start.date()} -> "
        f"{net.index[-1].date()} ({len(net)} months); costs {BASE_COST_BP} bp per unit traded"
    )
    table = pd.DataFrame({k: pm.summary(net[k], turn[k]) for k in net}).T
    print(table.round(3).to_string())
    print(f"\ncorrelation carry vs momentum: {net['Carry'].corr(net['Momentum']):.2f}")

    print("\nSharpe vs cost (bp per unit traded):")
    sens = {}
    for bp in [0, 2, 3, 5, 10]:
        sens[bp] = {
            k: pm.sharpe(run_backtest(w, rets, bp).net.loc[start:]) for k, w in weights.items()
        }
    print(pd.DataFrame(sens).round(2).to_string())

    print("\nCrash windows, cumulative net return:")
    crash = {
        name: {k: (1 + net[k].loc[a:b]).prod() - 1 for k in net} for name, (a, b) in CRASHES.items()
    }
    print(pd.DataFrame(crash).T.map(lambda x: f"{x:+.1%}").to_string())
    jan15 = w_carry.loc["2014-12"].iloc[0]
    print(
        f"carry position held in Jan 2015 (decided Dec 2014): "
        f"{ {c: round(v, 2) for c, v in jan15.items() if v != 0} }"
    )
    print(f"CHF spot return Jan 2015: {spot['CHF'].pct_change().loc['2015-01'].iloc[0]:+.1%}")
    worst = net["Carry"].nsmallest(5)
    print("worst carry months:", {d.strftime("%Y-%m"): f"{v:+.1%}" for d, v in worst.items()})

    # Figure: cumulative wealth, drawdown, rolling 36m Sharpe (one row each, same 3 series)
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for k in net:
        axes[0].plot(pm.wealth(net[k]), color=COLORS[k], label=k)
        axes[1].plot(pm.drawdown(net[k]) * 100, color=COLORS[k], label=k)
        axes[2].plot(pm.rolling_sharpe(net[k]), color=COLORS[k], label=k)
    axes[0].set_yscale("log")
    ticks = [0.6, 0.8, 1.0, 1.5, 2.0, 2.5]
    axes[0].set_yticks(ticks, [f"{t:g}" for t in ticks])
    axes[0].yaxis.set_minor_formatter(plt.NullFormatter())
    axes[0].set_title("Growth of $1 (log scale, net of 3bp costs)", loc="left", color=TEXT)
    axes[1].set_title("Drawdown from peak (%)", loc="left", color=TEXT)
    axes[2].set_title("Rolling 36-month Sharpe ratio", loc="left", color=TEXT)
    for ax in axes[1:]:
        ax.axhline(0, color=MUTED, lw=0.8)
    for _name, (a, b) in CRASHES.items():
        for ax in axes:
            ax.axvspan(
                pd.Timestamp(a),
                pd.Timestamp(b) + pd.offsets.MonthEnd(0),
                color="#ececec",
                lw=0,
                zorder=0,
            )
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle(
        "G10 FX vs USD: long 3 / short 3, monthly (grey = carry crashes)",
        x=0.01,
        ha="left",
        color=TEXT,
    )
    fig.tight_layout()
    fig.savefig(FIG / "m2_fx_strategies.png", dpi=150)


if __name__ == "__main__":
    main()
