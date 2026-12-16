# Results

Data: FRED, downloaded 2026-12-16. Reproduce with `uv run python scripts/module1_curves.py`,
`scripts/module1_swaps.py`, `scripts/module2_fx.py` and `scripts/module3_fomc.py` (module 3 reads
the cached LLM scores; FOMC statements from federalreserve.gov, downloaded 2026-12-16).

## Module 1: US Treasury curve and swaps

- **Bootstrap**: every input par instrument is repriced to < 1e-15 (test threshold 1e-8), on all
  6,740 days from 2000-01-03 to 2026-12-14.
- **Nelson-Siegel / Svensson**, daily fit on bootstrapped zero rates (error in basis points):

  | model | median | 95th pct |
  |---|---|---|
  | Nelson-Siegel, lambda fixed at 2.2y | 8.5 | 19.0 |
  | Nelson-Siegel, lambda free each day | 6.3 | 14.4 |
  | Svensson | 3.9 | 9.2 |

  Fixed-lambda factors track simple curve measures: level vs 10y zero 0.85, slope vs (3m - 10y)
  0.98, curvature vs (2*2y - 3m - 10y) 0.89. The curve was inverted on 79% of days in 2000,
  48% in 2006, 100% in 2023 and 83% in 2024.
- **Swaps** ($10mm notional, payer, curve of 2026-12-14):

  | maturity | par rate | DV01 |
  |---|---|---|
  | 2y | 4.72% | $1,932 |
  | 5y | 4.70% | $4,514 |
  | 10y | 4.86% | $8,029 |
  | 30y | 5.24% | $15,235 |

  Analytic and finite-difference DV01 agree to 1e-6 relative. A 10y payer struck at last year's
  par rate (4.18%) is worth +$535,663 today. Key-rate DV01s sum to the parallel DV01.

![Nelson-Siegel factors](reports/figures/m1_ns_factors.png)
![Curve fits](reports/figures/m1_curve_fits.png)
![Key-rate DV01](reports/figures/m1_key_rate_dv01.png)

## Module 2: G10 FX carry and momentum

9 currencies vs USD, monthly, Feb 2000 to Nov 2026 (322 months), long 3 / short 3, equal weights,
net of 3bp per unit traded.

| strategy | ann. return | vol | Sharpe | Sortino | max drawdown | skew | turnover/yr |
|---|---|---|---|---|---|---|---|
| Carry | 3.0% | 7.0% | 0.45 | 0.66 | -28.1% | -0.66 | 1.1x |
| Momentum (12m) | -0.9% | 7.1% | -0.08 | -0.12 | -43.7% | 0.05 | 9.4x |
| Blend 50/50 | 1.2% | 5.3% | 0.25 | 0.34 | -20.7% | -0.70 | 5.1x |

- Carry is robust to costs (Sharpe 0.46 at 0bp, 0.44 at 10bp); momentum is not (-0.04 to -0.18).
- Crash windows (carry / momentum): Aug-Dec 2008 -23.4% / +10.9%; Jan 2015 -3.5% / -2.8%;
  Feb-Mar 2020 -7.3% / +5.3%. Correlation carry vs momentum: 0.10.
- Monthly VaR 95% / CVaR 95% for carry: 3.5% / 4.6%.

![FX strategies](reports/figures/m2_fx_strategies.png)

## Module 3: FOMC statement tone vs the 2-year yield

177 FOMC statements, Jan 2006 to Dec 2026 (173 with a rate decision). Each is scored -2 (very
dovish) to +2 (very hawkish) by Claude Sonnet 5.5 (JSON output with justification and quotes,
cached, total cost $0.81) and by a hand-written hawkish/dovish phrase dictionary. Regressions of
the 2-year Treasury yield change (bp) on the score, Newey-West t-stats.

| regressor | day 0: coef (bp) | t | 5 days: coef (bp) | t |
|---|---|---|---|---|
| LLM score (level) | 0.13 | 0.20 | 0.47 | 0.46 |
| dictionary score (level) | -0.50 | -0.57 | -0.66 | -0.48 |
| change in LLM score vs previous statement | 1.03 | 1.05 | 0.81 | 0.44 |
| change in dictionary score | 0.09 | 0.07 | 3.15 | 1.07 |

- **No significant signal over the full sample** (all R2 at or below 1%). The two scores agree
  (correlation 0.70); the LLM is not clearly better than the word count.
- Only 2020-2026 shows something: change in tone, day 0, LLM coef 2.75 bp (t 2.11), dictionary
  3.17 bp (t 2.25), 58 statements. With 4 subperiods x 2 scores tested, this is fragile.
- Why: markets react to the **surprise** against expectations, not to the tone, and the text is
  only part of the news (dot plot, press conference). Example: 13 Dec 2023, scored hawkish (+1)
  by the LLM, the 2-year fell 27bp on the day because the dot plot signalled cuts.
- Bias the result is honest about: the LLM knows what happened after each meeting (hindsight).
  Here it does not create a fake signal, but in a positive result it would have to be ruled out.

![FOMC tone](reports/figures/m3_fomc_tone.png)

