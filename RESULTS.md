# Results

Data: FRED, downloaded 2026-12-16. Reproduce with `uv run python scripts/module1_curves.py`
and `uv run python scripts/module1_swaps.py`.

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
