"""Download and cache FRED time series.

Why a cache: results must be reproducible and we must not hit FRED on every run.
Each series is stored as ``data/raw/fred/<ID>.csv`` next to ``<ID>.meta.json``, which records
the download date (FRED revises and extends series, so the date tells which vintage we used).

We use FRED's public CSV endpoint: no API key needed.
"""

from __future__ import annotations

import io
import json
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
DEFAULT_CACHE = Path(__file__).resolve().parents[3] / "data" / "raw" / "fred"

# US Treasury constant-maturity par yields, in percent. Key = maturity in years.
UST_SERIES: dict[float, str] = {
    1 / 12: "DGS1MO",
    0.25: "DGS3MO",
    0.5: "DGS6MO",
    1.0: "DGS1",
    2.0: "DGS2",
    3.0: "DGS3",
    5.0: "DGS5",
    7.0: "DGS7",
    10.0: "DGS10",
    20.0: "DGS20",
    30.0: "DGS30",
}


def _parse_fred_csv(text: str, series_id: str) -> pd.Series:
    """FRED CSV = a date column + one value column; missing days are '.' or empty."""
    df = pd.read_csv(io.StringIO(text))
    date_col = df.columns[0]
    s = pd.to_numeric(df[series_id], errors="coerce")
    s.index = pd.to_datetime(df[date_col])
    s.index.name = "date"
    s.name = series_id
    return s.dropna()


def get_series(series_id: str, cache_dir: Path = DEFAULT_CACHE, refresh: bool = False) -> pd.Series:
    """Return a FRED series, downloading it only if it is not cached (or if refresh=True)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / f"{series_id}.csv"
    meta_path = cache_dir / f"{series_id}.meta.json"

    if refresh or not csv_path.exists():
        with urllib.request.urlopen(FRED_CSV_URL.format(series_id=series_id), timeout=60) as r:
            text = r.read().decode("utf-8")
        csv_path.write_text(text, encoding="utf-8")
        meta = {"series_id": series_id, "downloaded_at_utc": datetime.now(UTC).isoformat()}
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        time.sleep(0.5)  # be polite to FRED when downloading many series in a row

    return _parse_fred_csv(csv_path.read_text(encoding="utf-8"), series_id)


def download_date(series_id: str, cache_dir: Path = DEFAULT_CACHE) -> str:
    """Download timestamp of the cached vintage (to print in reports)."""
    meta = json.loads((cache_dir / f"{series_id}.meta.json").read_text(encoding="utf-8"))
    return meta["downloaded_at_utc"]


def get_ust_par_curve(cache_dir: Path = DEFAULT_CACHE, refresh: bool = False) -> pd.DataFrame:
    """Daily US Treasury par yields as decimals (0.045 = 4.5%), columns = maturity in years.

    Rows with a missing tenor are kept (e.g. 20y was not published 1987-1993, 30y 2002-2006);
    the curve code decides how to handle gaps.
    """
    cols = {mat: get_series(sid, cache_dir, refresh) / 100.0 for mat, sid in UST_SERIES.items()}
    df = pd.DataFrame(cols).sort_index()
    df.columns.name = "maturity_years"
    return df
