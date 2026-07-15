"""Data acquisition and cleaning for the pairs-trading backtest.

Universe: ~50 liquid US-listed ETFs across sectors, countries, bonds and
commodities. Prices are daily adjusted closes from Yahoo Finance via yfinance
(auto_adjust=True folds dividends and splits into the "Close" column).

Missing-data policy (explicit):
  1. A ticker must have its first valid price within `max_late_start_days`
     business days of the requested start date, and its last valid price
     within the same tolerance of the end of the sample. Otherwise it is
     dropped (insufficient history) and reported.
  2. A surviving ticker may have at most `max_missing_frac` missing days over
     its valid span; otherwise it is dropped and reported.
  3. Remaining gaps are forward-filled up to `ffill_limit` consecutive days.
  4. Any calendar row that still contains a NaN (or a non-positive price,
     which would break the log transform) is dropped for all tickers, so the
     panel stays rectangular. The number of dropped rows is reported.
"""

from __future__ import annotations

import os

import pandas as pd

SECTOR_ETFS = [
    "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY",
    "XLRE", "XLC",  # late inceptions (2015-10 / 2018-06): expected drops
]
COUNTRY_ETFS = [
    "EWA", "EWC", "EWD", "EWG", "EWH", "EWI", "EWJ", "EWL", "EWN", "EWP",
    "EWQ", "EWS", "EWT", "EWU", "EWW", "EWY", "EWZ", "EZA", "FXI",
]
BROAD_ETFS = ["SPY", "QQQ", "DIA", "IWM", "EEM", "EFA"]
BOND_ETFS = ["AGG", "BND", "TLT", "IEF", "SHY", "LQD", "HYG", "TIP", "EMB", "MUB"]
COMMODITY_ETFS = ["GLD", "IAU", "SLV", "GDX", "USO", "UNG", "DBC", "DBA"]

UNIVERSE = SECTOR_ETFS + COUNTRY_ETFS + BROAD_ETFS + BOND_ETFS + COMMODITY_ETFS


def download_prices(tickers, start, end=None, cache_path="data/prices.csv"):
    """Return a DataFrame of daily adjusted closes, one column per ticker.

    Results are cached to CSV so repeated runs don't hit Yahoo. Delete the
    cache file to force a fresh download.
    """
    if cache_path and os.path.exists(cache_path):
        print(f"Loading cached prices from {cache_path}")
        return pd.read_csv(cache_path, index_col=0, parse_dates=True)

    import yfinance as yf

    print(f"Downloading {len(tickers)} tickers from Yahoo Finance...")
    raw = yf.download(
        tickers, start=start, end=end, auto_adjust=True,
        progress=False, threads=True,
    )
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    prices = prices.dropna(how="all").sort_index()
    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None)

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        prices.to_csv(cache_path)
        print(f"Cached prices to {cache_path}")
    return prices


def clean_prices(prices, start, max_missing_frac=0.02, ffill_limit=5,
                 max_late_start_days=10):
    """Apply the missing-data policy described in the module docstring.

    Returns (clean, report): the rectangular price panel and a dict with the
    dropped tickers (and why) plus the number of calendar rows removed.
    """
    start = pd.Timestamp(start)
    prices = prices.loc[prices.index >= start]
    required_start = start + pd.offsets.BDay(max_late_start_days)
    required_end = prices.index.max() - pd.offsets.BDay(max_late_start_days)

    dropped = {}
    keep = []
    for col in prices.columns:
        s = prices[col]
        first, last = s.first_valid_index(), s.last_valid_index()
        if first is None or first > required_start:
            first_str = first.date() if first is not None else "never"
            dropped[col] = f"history starts {first_str}, after cutoff {required_start.date()}"
            continue
        if last < required_end:
            dropped[col] = f"history ends {last.date()}, before cutoff {required_end.date()}"
            continue
        missing_frac = s.loc[first:last].isna().mean()
        if missing_frac > max_missing_frac:
            dropped[col] = f"{missing_frac:.1%} of days missing"
            continue
        keep.append(col)

    clean = prices[keep].ffill(limit=ffill_limit)
    n_before = len(clean)
    clean = clean.dropna(how="any")
    clean = clean[(clean > 0).all(axis=1)]

    report = {"dropped": dropped, "rows_dropped": n_before - len(clean)}
    return clean, report
