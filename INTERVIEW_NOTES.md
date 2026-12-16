# Interview notes

Five questions a global-macro quant would ask per module, with short answers.

## Module 1: yield curve and swaps

**1. Why bootstrap instead of fitting a smooth curve to the par yields directly?**
Bootstrapping gives a discount curve that reprices every input instrument exactly (here to ~1e-16).
That is the property you need for pricing and hedging: if the curve misprices its own hedging
instruments, risk numbers are wrong. Smooth parametric fits (Nelson-Siegel) are for *describing*
the curve and building signals, not for marking a book. Each step is a 1-D root search because
coupon dates between two nodes are interpolated and depend on the new node.

**2. Why log-linear interpolation of discount factors?**
It means piecewise-constant instantaneous forward rates. Discount factors stay positive, and
decreasing while forwards are positive, and nothing oscillates between nodes (unlike a cubic
spline on zero rates). It is also local: bumping one node only moves the curve between its two
neighbours, so key-rate risks are clean and sum exactly to the parallel DV01. Downside: forwards
are discontinuous at the nodes, which is bad for pricing forward-starting products.

**3. Why does a swap at the par rate have zero value, and why does your par swap rate equal the
Treasury par yield?**
At inception nobody pays anybody, so the fixed leg and the float leg must have the same value:
K = (1 - D(T)) / annuity. Single-curve, the float leg telescopes to 1 - D(T), like a floating-rate
note worth par. Because I discount on the Treasury curve with the same semiannual schedule, the
par swap rate *is* the par bond yield. In reality USD swaps discount on SOFR (overnight rate), so
they differ: that gap is the swap spread, which has been negative at long maturities since 2008
(balance-sheet costs of holding Treasuries). It is a stated simplification of this project.

**4. How do you know your DV01 is right?**
Two independent methods: the analytic derivative (dD/dz = -t D) and a central finite difference
of the full repricing. They agree to ~1e-6 relative for 1bp bumps, and to 1e-9 for 0.01bp bumps,
which is what the O(h^2) error of a central difference predicts. Sanity check: a 10y par swap has
DV01 ~ $8,000 per $10mm, i.e. a duration of ~8 years, as expected at ~4.9% rates. Key-rate DV01s
show where the risk sits: almost all of a 10y swap's risk is on the 10y node, with a tail on 7y.

**5. Why fix lambda in Nelson-Siegel when a free lambda fits better?**
Free lambda: median error 6.3bp vs 8.5bp fixed. But with a free lambda the slope and curvature
loadings change shape every day, so the betas trade off against each other: the 99th percentile
daily move of the curvature factor is 390bp vs 69bp with lambda fixed. For a time series of
factors (signals, regressions) you need each factor to mean the same thing every day (Diebold
and Li, 2006). I pick the one lambda (2.2y) that minimises total error over 2000-2026. Svensson
fits best (3.9bp) but overfits idiosyncratic points such as the 20y bond, which trades cheap
relative to the 30y.

**Data caveats to mention:** the 30y yield on FRED for 2002-2006 is a Treasury extrapolation (the
bond was not issued); the 1-month bill starts in Aug 2001; bill yields are noisy (money-market
demand), which hurts the short end of every parametric fit.
