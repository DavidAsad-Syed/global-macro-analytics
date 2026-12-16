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

## Module 2: FX carry backtest

**1. Why is the carry return "spot change plus rate differential"? Isn't that ignoring the forward?**
It *is* the forward return, by covered interest parity: F = S (1 + i_USD/12) / (1 + i_X/12), so
buying X forward and selling at spot next month earns about dS/S + (i_X - i_USD)/12. I don't have
free forward data, so I build the forward from rates. The gap (cross-currency basis) is a few bp
normally but blew out in 2008, so my 2008 numbers are approximate. Also: OECD rates are 3-month
interbank monthly averages, not the 1-month forward-implied rate.

**2. If uncovered interest parity held, what would carry earn? Why does it earn something?**
Zero: the high-rate currency would depreciate by exactly the rate gap. Empirically it doesn't
(forward premium puzzle, Fama 1984), so carry earns a premium. The standard explanation is crash
risk: carry loses in global risk-off episodes when funding currencies (JPY, CHF) rally. My
numbers show it: skew -0.66, worst months Oct 2008 -10.5%, Sep 2008 -6.6%, Mar 2020 -5.5%, and
-23% from Aug to Dec 2008. "Up the stairs, down the elevator."

**3. How do you guarantee no look-ahead bias?**
Weights decided at month end t only earn the return of month t+1 (weights.shift(1) * returns).
The rate used in month t+1's carry is the one known at t. Two tests: (a) rewriting all data
after a date leaves every earlier weight unchanged; (b) a position decided at t never earns the
return of month t. Data subtlety: OECD monthly rates are averages, only known at month end, so
they are stamped at month end; FX is the month-end close from daily data, not FRED's monthly
average (averages smooth returns and fake autocorrelation).

**4. Your momentum strategy loses money. Is the backtest broken?**
No, it matches the literature: FX momentum in G10 has been weak since the 2000s (it is stronger
in emerging currencies and at shorter horizons). It is also cost-sensitive: turnover is ~9.4x
notional per year vs ~1.1x for carry, so its Sharpe falls from -0.04 at zero cost to -0.18 at
10bp. Its value is as a hedge: correlation with carry is 0.10, and it made +10.9% in the 2008
carry crash and +5.3% in Feb-Mar 2020. The 50/50 blend has a lower max drawdown (-21% vs -28%)
but a lower Sharpe (0.25 vs 0.45) because momentum's mean is negative here. I would not claim
momentum is a good standalone strategy.

**5. What would you improve before trading this?**
(1) Real forward points and bid-ask instead of a flat 3bp; (2) volatility scaling (carry legs
with different vols, e.g. NZD vs EUR, are not equal risk); (3) daily or weekly risk management,
since monthly sampling hides intramonth crashes: in Jan 2015 the CHF jumped ~30% intraday, but
month-end to month-end it was +7.9% vs USD, so the carry short CHF only lost 3.5% in my data;
(4) a longer and wider sample (emerging currencies) for statistical power: with 322 months, a
Sharpe of 0.45 has a standard error of about 0.2, so it is significant but not by much.

**Data fixes to mention:** EUR rate = German 3m interbank (euro-area series stopped Jan 2026);
GBP = 3m interbank extended with the overnight rate after Jan 2026; JPY = 3m interbank
back-filled with the call rate before Apr 2002.

## Module 3: LLM scoring of FOMC statements

**1. Walk me through the pipeline.**
Scrape the statement links from the Fed's calendar and historical pages (link text "Statement"),
cache the raw HTML, extract the body text, remove boilerplate and the list of voters. Score each
statement two ways: a phrase dictionary (baseline) and Claude with a fixed JSON schema (score
-2..+2, justification, quotes). Align with the 2-year Treasury yield: the statement comes out at
2pm and the yield is an end-of-day value, so day-0 change = close on the day minus the previous
close; weekend releases go to the next trading day. Regress the change on the score, Newey-West
t-stats, subperiods.

**2. The result is not significant. Is the project a failure?**
No: it is the expected result and I can explain it. A statement's tone is mostly anticipated:
the market has priced the decision, so only the surprise moves yields. The tone level has
t = 0.2; the change in tone vs the previous statement, a crude surprise proxy, has t = 1.05. And
much of the news is outside the text (dot plot, press conference): on 13 Dec 2023 the LLM
scored the statement hawkish but the 2-year fell 27bp because the dot plot showed cuts. A
signal that is never tested against a baseline and never shown failing would worry me more.

**3. Why compare with a dictionary?**
To know whether the LLM adds anything. Here the two correlate at 0.70 and neither is significant,
so the LLM's extra cost buys a better read of nuance (it understands "some further policy
firming may be needed") but no measurable trading value in this test. The dictionary was written
before running the regressions, so it was not tuned on the result.

**4. What is hindsight (look-ahead) bias with an LLM, and what did you do?**
The model was trained on text written after these meetings, so it "knows" that e.g. 2022 was a
hiking cycle. It could score with that knowledge rather than from the text. I limited it (no
date, no voter names in the input, prompt says to judge only the text) but cannot remove it. A
clean test needs a model whose training data stops before the sample, or only statements
released after the model's training cutoff. Since my result is null, the bias did not create a
fake signal, but any positive result would have to clear this.

**5. How would you improve it?**
(1) Use a real surprise: tone minus what was expected, or yield changes in a 30-minute window
around 2pm from intraday futures data instead of end-of-day yields; (2) add the press-conference
transcript and the dot plot; (3) score paragraph by paragraph (inflation, labour, guidance)
instead of one number; (4) test on statements after the model's training cutoff. Cost control:
input tokens counted with the free counting endpoint before scoring; everything is cached, so
re-running the report costs nothing (full scoring was $0.81).

