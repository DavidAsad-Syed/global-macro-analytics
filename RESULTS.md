# Results (one page)

Data downloaded 2026-12-16: FRED (yields, rates, FX) and federalreserve.gov (FOMC statements).
Full tables and figures: [reports/detailed_results.md](reports/detailed_results.md).

## 1. US Treasury curve and swaps (daily, 2000-2026, 6,740 days)

- Bootstrap reprices every input bond to < 1e-15 on every day.
- Daily curve fit error, median / 95th percentile (bp): Nelson-Siegel 8.5 / 19.0 (fixed lambda),
  6.3 / 14.4 (free lambda); Svensson 3.9 / 9.2. The 3 Nelson-Siegel factors track level, slope
  and curvature (correlation 0.85 / 0.98 / 0.89).
- $10mm payer swaps on the 2026-12-14 curve: 10y par rate 4.86%, DV01 $8,029 (analytic and
  bump-and-reprice agree to 1e-6); key-rate DV01s sum to the parallel DV01.

## 2. G10 currency carry and momentum (monthly, 2000-2026, 322 months, net of 3bp costs)

| strategy | ann. return | vol | Sharpe | max drawdown | skew |
|---|---|---|---|---|---|
| Carry | 3.0% | 7.0% | 0.45 | -28.1% | -0.66 |
| Momentum (12 months) | -0.9% | 7.1% | -0.08 | -43.7% | 0.05 |
| Blend 50/50 | 1.2% | 5.3% | 0.25 | -20.7% | -0.70 |

- Carry earns a premium but crashes in risk-off episodes: -23.4% in Aug-Dec 2008, -7.3% in
  Feb-Mar 2020. Momentum hedges it (+10.9% and +5.3%), correlation 0.10, but loses on its own.
- Carry is robust to costs (Sharpe 0.46 at 0bp, 0.44 at 10bp). No look-ahead (tested).

## 3. FOMC statement tone vs the 2-year yield (177 statements, 2006-2026)

Statements scored -2 (dovish) .. +2 (hawkish) by Claude Sonnet 5.5 ($0.81 in total) and by a
phrase dictionary; 2-year yield change regressed on the score (Newey-West t-stats).

| regressor | day 0 coef (bp) | t | 5 days coef (bp) | t |
|---|---|---|---|---|
| LLM score | 0.13 | 0.20 | 0.47 | 0.46 |
| change in LLM score | 1.03 | 1.05 | 0.81 | 0.44 |
| change in dictionary score | 0.09 | 0.07 | 3.15 | 1.07 |

- No significant signal over the full sample; LLM and dictionary agree (correlation 0.70).
  Only 2020-2026 shows t ~ 2.1 (58 statements, several tests run: fragile).
- Markets price the surprise, not the tone, and much of the news is outside the text: on
  2023-12-13 the statement read hawkish but the 2-year fell 27bp on a dovish dot plot.
- The LLM knows what happened after each meeting (hindsight bias): limited (no dates, no voter
  names) but not removable; it would have to be ruled out for any positive result.

## Main limits

Treasury curve used as a proxy for the swap (SOFR) curve; FX forwards built from interest rates
(no cross-currency basis), monthly data hides intramonth crashes; FOMC test uses end-of-day
yields instead of intraday windows around the 2pm release.
