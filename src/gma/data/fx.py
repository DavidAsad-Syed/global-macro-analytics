"""Monthly FX spot rates and short-term interest rates for the G10 carry universe (vs USD).

Conventions:
- Spot S = USD per 1 unit of foreign currency (so S up = foreign currency appreciates).
  FRED quotes some pairs the other way (e.g. DEXJPUS = yen per dollar): we invert those.
- Spot is sampled at the last trading day of each month from DAILY series. FRED's monthly FX
  series are monthly averages, which smooth returns and create fake autocorrelation.
- Short rates: OECD 3-month interbank rates (annual %, monthly averages). A monthly average is
  only known once the month is over, so the value for month m is stamped at the END of month m.

Data fixes (series that are stale or start late on FRED, checked 2026-12-16):
- EUR: euro-area series stops in Jan 2026 -> German 3m interbank (tracks Euribor closely).
- GBP: 3m interbank stops in Jan 2026 -> extended with the UK overnight (call money) rate.
- JPY: 3m interbank starts in Apr 2002 -> back-filled with the Japanese call money rate.
"""

from __future__ import annotations

import pandas as pd

from gma.data.fred import get_series

# currency -> (FRED daily series, True if quoted as USD per foreign unit)
FX_SERIES: dict[str, tuple[str, bool]] = {
    "EUR": ("DEXUSEU", True),
    "JPY": ("DEXJPUS", False),
    "GBP": ("DEXUSUK", True),
    "CHF": ("DEXSZUS", False),
    "CAD": ("DEXCAUS", False),
    "AUD": ("DEXUSAL", True),
    "NZD": ("DEXUSNZ", True),
    "NOK": ("DEXNOUS", False),
    "SEK": ("DEXSDUS", False),
}

# currency -> (main 3m series, fallback series used where the main one is missing)
RATE_SERIES: dict[str, tuple[str, str | None]] = {
    "USD": ("IR3TIB01USM156N", None),
    "EUR": ("IR3TIB01DEM156N", None),
    "JPY": ("IR3TIB01JPM156N", "IRSTCI01JPM156N"),
    "GBP": ("IR3TIB01GBM156N", "IRSTCI01GBM156N"),
    "CHF": ("IR3TIB01CHM156N", None),
    "CAD": ("IR3TIB01CAM156N", None),
    "AUD": ("IR3TIB01AUM156N", None),
    "NZD": ("IR3TIB01NZM156N", None),
    "NOK": ("IR3TIB01NOM156N", None),
    "SEK": ("IR3TIB01SEM156N", None),
}

START = "1999-01"  # the euro exists from January 1999


def monthly_spot() -> pd.DataFrame:
    """Month-end spot, USD per foreign unit; columns = currencies."""
    out = {}
    for ccy, (sid, usd_per_fx) in FX_SERIES.items():
        daily = get_series(sid)
        daily = daily if usd_per_fx else 1.0 / daily
        out[ccy] = daily.resample("ME").last()
        last_day = daily.index.max()
        if last_day < last_day + pd.offsets.BMonthEnd(0):  # current month not finished yet
            out[ccy] = out[ccy].iloc[:-1]
    return pd.DataFrame(out).loc[START:]


def monthly_rates() -> pd.DataFrame:
    """Short rates in decimals (0.04 = 4%), stamped at month end; columns include USD."""
    out = {}
    for ccy, (main, fallback) in RATE_SERIES.items():
        s = get_series(main)
        if fallback is not None:
            s = s.combine_first(get_series(fallback))  # main where it exists, else fallback
        s.index = s.index + pd.offsets.MonthEnd(0)  # monthly average known at month end
        out[ccy] = s / 100.0
    return pd.DataFrame(out).loc[START:]
