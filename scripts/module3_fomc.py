"""Module 3 report: does the tone of FOMC statements explain the 2-year Treasury yield move?

Reads only caches: run the LLM scoring once beforehand (see gma.signals.fomc_llm), this script
never calls the API.  Run: uv run python scripts/module3_fomc.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from gma.data.fomc import get_corpus
from gma.data.fred import download_date, get_series
from gma.metrics.regression import event_changes, ols_robust
from gma.signals.fomc_dictionary import score_corpus as dict_scores
from gma.signals.fomc_llm import actual_cost, model_name
from gma.signals.fomc_llm import score_corpus as llm_scores

FIG = Path(__file__).resolve().parents[1] / "reports" / "figures"
BLUE, ORANGE, TEXT, MUTED = "#257de0", "#f47230", "#191919", "#666666"
NW_LAGS = 1  # statements are ~6 weeks apart: 5-day windows do not overlap
SUBPERIODS = {
    "2006-2008 (rates moving)": ("2006", "2008"),
    "2009-2015 (zero lower bound)": ("2009", "2015"),
    "2016-2019 (normalisation)": ("2016", "2019"),
    "2020-2026 (covid, inflation)": ("2020", "2026"),
}
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e5e5e5",
        "grid.linewidth": 0.6,
        "font.size": 9,
        "lines.linewidth": 1.4,
        "axes.edgecolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)


def reg_row(df: pd.DataFrame, y: str, xs: list[str]) -> dict:
    r = ols_robust(df[y], df[xs], lags=NW_LAGS)
    row = {f"{x} coef": r.loc[x, "coef"] for x in xs} | {f"{x} t": r.loc[x, "t"] for x in xs}
    return row | {"R2": r.attrs["r2"], "n": r.attrs["n"]}


def main() -> None:
    corpus = get_corpus()
    llm = llm_scores(corpus)  # cache only
    if llm["llm_score"].isna().any():
        raise SystemExit(f"{llm['llm_score'].isna().sum()} statements not scored yet")
    dgs2 = get_series("DGS2")
    df = (
        dict_scores(corpus["text"]).join(llm[["llm_score"]]).join(event_changes(dgs2, corpus.index))
    )
    df["llm_score"] = df["llm_score"].astype(float)
    df["d_llm"] = df["llm_score"].diff()  # change in tone vs previous statement
    df["d_dict"] = df["dict_score"].diff()
    # Unscheduled liquidity announcements (swap lines etc.) carry no rate decision.
    df["rate_stmt"] = corpus["text"].str.contains("federal funds rate", case=False)

    print(
        f"{len(df)} statements {df.index[0].date()} -> {df.index[-1].date()}, "
        f"{df.rate_stmt.sum()} with a rate decision; LLM {model_name()}, "
        f"cost ${actual_cost(llm):.2f}; FRED DGS2 vintage {download_date('DGS2')[:10]}"
    )
    print("LLM score counts:", df.llm_score.value_counts().sort_index().astype(int).to_dict())
    print(f"corr(LLM, dictionary) = {df.llm_score.corr(df.dict_score):.2f}")
    print(
        f"mean |2y change| on day 0: {df.d1.abs().mean():.1f} bp, over 5 days: "
        f"{df.d5.abs().mean():.1f} bp"
    )

    specs = {
        "LLM level": ["llm_score"],
        "dictionary level": ["dict_score"],
        "LLM change": ["d_llm"],
        "dictionary change": ["d_dict"],
        "LLM + dictionary change": ["d_llm", "d_dict"],
    }
    rate = df[df.rate_stmt]
    for y, label in [("d1", "day 0"), ("d5", "5 days")]:
        print(f"\n2y yield change in bp, {label}, Newey-West t ({NW_LAGS} lag), rate statements:")
        tab = pd.DataFrame({name: reg_row(rate, y, xs) for name, xs in specs.items()}).T
        print(tab.round(2).to_string())

    print("\nSubperiods, day-0 change on LLM change (rate statements):")
    sub = {}
    for name, (a, b) in SUBPERIODS.items():
        r_llm = reg_row(rate.loc[a:b], "d1", ["d_llm"])
        r_dict = reg_row(rate.loc[a:b], "d1", ["d_dict"])
        sub[name] = {
            "n": r_llm["n"],
            "LLM coef": r_llm["d_llm coef"],
            "LLM t": r_llm["d_llm t"],
            "dict coef": r_dict["d_dict coef"],
            "dict t": r_dict["d_dict t"],
        }
    print(pd.DataFrame(sub).T.round(2).to_string())

    big = rate.reindex(rate.d1.abs().nlargest(8).index)[["llm_score", "d_llm", "dict_score", "d1"]]
    print("\nLargest day-0 moves:\n" + big.round(2).to_string())

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.5), height_ratios=[1.3, 1])
    a1.step(df.index, df.llm_score, where="post", color=BLUE, label=f"LLM score ({model_name()})")
    a1.plot(df.index, df.dict_score * 2, color=ORANGE, lw=1, alpha=0.8, label="dictionary score x2")
    a1.set_ylabel("tone (-2 dovish .. +2 hawkish)")
    ax2 = a1.twinx()
    ax2.plot(
        dgs2.loc[df.index[0] :].index,
        dgs2.loc[df.index[0] :],
        color=MUTED,
        lw=0.8,
        label="2y yield (rhs, %)",
    )
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    a1.legend(h1 + h2, l1 + l2, loc="upper center", ncol=3, frameon=False, fontsize=8)
    a1.set_title("FOMC statement tone vs 2-year yield", color=TEXT, loc="left")

    jitter = rate.d_llm + (rate.index.day_of_year % 7 - 3) * 0.03
    a2.scatter(jitter, rate.d1, s=12, color=BLUE, alpha=0.7)
    a2.axhline(0, color=MUTED, lw=0.6)
    a2.set_xlabel("change in LLM score vs previous statement")
    a2.set_ylabel("2y change on day 0 (bp)")
    a2.set_title("Tone change vs same-day 2y move (rate statements)", color=TEXT, loc="left")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "m3_fomc_tone.png", dpi=150)


if __name__ == "__main__":
    main()
