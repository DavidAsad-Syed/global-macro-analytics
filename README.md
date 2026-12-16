# Global Macro Analytics

Rates, FX and central-bank research library in Python: US Treasury yield curves and swap risk,
a currency carry backtest, and a test of whether the tone of Federal Reserve statements, scored
by a large language model, moves the 2-year Treasury yield.

## Key numbers

- **Yield curve**: daily Svensson fit of the US Treasury curve 2000-2026, median error 3.9bp
  (Nelson-Siegel 6.3bp); bootstrap reprices every bond to < 1e-15.
- **Swaps**: $10mm 10-year payer swap, DV01 $8,029, key-rate DV01s sum to the parallel DV01.
- **FX carry**: G10 carry Sharpe 0.45 net of costs (2000-2026), but -23% in late 2008;
  12-month momentum loses (Sharpe -0.08) and hedges carry crashes.
- **FOMC tone**: 177 statements scored by Claude for $0.81; no significant link with the 2-year
  yield move (t = 0.2), because markets react to surprises, not tone. A null result, explained.

One-page summary: [RESULTS.md](RESULTS.md). Full tables: [reports/detailed_results.md](reports/detailed_results.md).
Interview-style Q&A on each module: [INTERVIEW_NOTES.md](INTERVIEW_NOTES.md).

## Modules

| module | what | code |
|---|---|---|
| 1. Curve and swaps | bootstrap of zero rates, Nelson-Siegel / Svensson fits, swap pricing, DV01 and key-rate DV01 | `gma.curves`, `gma.swaps`, `scripts/module1_*.py` |
| 2. FX carry | 9 currencies vs USD, monthly long 3 / short 3 on carry, momentum and a 50/50 blend, costs, crash analysis | `gma.fx`, `gma.signals.cross_section`, `gma.backtest`, `scripts/module2_fx.py` |
| 3. FOMC tone | statement scraper, phrase-dictionary baseline, Claude scorer (JSON output, cached), event study with Newey-West t-stats | `gma.data.fomc`, `gma.signals.fomc_*`, `gma.metrics.regression`, `scripts/module3_fomc.py` |

![Nelson-Siegel factors](reports/figures/m1_ns_factors.png)
![FX strategies](reports/figures/m2_fx_strategies.png)
![FOMC tone](reports/figures/m3_fomc_tone.png)

## Reproduce

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest                              # 90 tests, no network needed
uv run python scripts/module1_curves.py    # ~1 min the first time, then cached
uv run python scripts/module1_swaps.py
uv run python scripts/module2_fx.py
uv run python scripts/module3_fomc.py      # needs the LLM scores, see below
```

Data is downloaded on first use from public sources (FRED CSV, no key; federalreserve.gov) and
cached in `data/raw/` with its download date. Module 3 scoring needs an Anthropic API key: copy
`.env.example` to `.env`, fill `ANTHROPIC_API_KEY` and `LLM_MODEL`, then run
`score_corpus(get_corpus(), allow_api=True)` from `gma.signals.fomc_llm` once (about $0.81 with
Claude Sonnet 5.5). Results are cached, so the report script never calls the API.

## Limits

- The Treasury curve stands in for the swap (SOFR) curve, so swap rates are approximate.
- FX forwards are built from 3-month interest rates (covered interest parity), with no
  cross-currency basis or bid-ask spread; monthly data hides intramonth crashes.
- The FOMC test uses end-of-day yields, not an intraday window around the 2pm release, and the
  LLM has seen what happened after each meeting (hindsight bias).

## AI use

This project was developed with the help of Claude (Anthropic) as a coding assistant. Module 3
also uses Claude through the Anthropic API to score the statements.
