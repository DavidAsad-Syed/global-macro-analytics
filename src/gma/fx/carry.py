"""Monthly excess returns of being long a foreign currency, funded in USD.

Long 1 USD worth of currency X from month end t to t+1, financed by borrowing USD:

    r_{t+1} = S_{t+1} / S_t - 1  +  (i_X,t - i_USD,t) / 12

The second term is the carry. Why this is the forward return: covered interest parity says
F_t = S_t * (1 + i_USD / 12) / (1 + i_X / 12), so buying X forward and selling it spot at t+1
earns S_{t+1} / F_t - 1 ~ (S_{t+1} / S_t - 1) + (i_X - i_USD) / 12. We approximate forwards by
the rate differential because free forward data does not exist. The gap (cross-currency basis)
is a few bp in normal times but widened sharply in 2008.

Both rates are known at t (they are fixed for the month), so the carry is not look-ahead.
"""

from __future__ import annotations

import pandas as pd


def rate_differential(rates: pd.DataFrame) -> pd.DataFrame:
    """i_X - i_USD for each currency, known at month end t. This is the carry signal."""
    return rates.drop(columns="USD").sub(rates["USD"], axis=0)


def excess_returns(spot: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    """Return over (t-1, t], stamped at t: spot change plus last month's carry.

    Rates are forward-filled at most 2 months: the OECD publishes with a lag of a few weeks,
    and in a live system the last published value is what you would use.
    """
    diff = rate_differential(rates).reindex(spot.index).ffill(limit=2)
    spot_ret = spot.pct_change(fill_method=None)
    return (spot_ret + diff.shift(1) / 12.0).iloc[1:]
