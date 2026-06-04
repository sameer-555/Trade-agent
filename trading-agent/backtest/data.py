"""
backtest/data.py — Historical data loading for backtesting.

Priority order:
  1. Local CSV directory (Kaggle / NSE downloaded data)
  2. jugaad-data (NSE official, daily + intraday where available)
  3. yfinance (15m limited to ~60 days; daily unlimited)

Place Kaggle CSVs in backtest/data_cache/ with filename = SYMBOL.csv
Kaggle dataset: https://www.kaggle.com/datasets/rohanrao/nifty50-stock-market-data
             or: https://www.kaggle.com/datasets/saurabhshahane/bse-stocks-data-15-minute-interval-historical
"""

import logging
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

DATA_CACHE_DIR = Path(__file__).parent / "data_cache"
DATA_CACHE_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def load_ohlcv(
    symbol: str,
    interval: str = "15m",
    start: Optional[date] = None,
    end: Optional[date] = None,
) -> Optional[pd.DataFrame]:
    """
    Load OHLCV data for *symbol* trying each source in priority order.
    Returns a DataFrame with DatetimeIndex and columns Open/High/Low/Close/Volume,
    or None if all sources fail.

    interval: "15m" | "1d"
    """
    if start is None:
        start = date.today() - timedelta(days=365)
    if end is None:
        end = date.today()

    # 1. Local CSV (Kaggle)
    df = _load_from_csv(symbol, interval)
    if df is not None and not df.empty:
        df = _slice(df, start, end)
        if len(df) > 50:
            logger.debug("CSV: %d rows for %s (%s)", len(df), symbol, interval)
            return df

    # 2. jugaad-data (daily only — intraday not supported on free tier)
    if interval == "1d":
        df = _load_from_jugaad(symbol, start, end)
        if df is not None and not df.empty:
            logger.debug("jugaad: %d rows for %s", len(df), symbol)
            return df

    # 3. yfinance
    df = _load_from_yfinance(symbol, interval, start, end)
    if df is not None and not df.empty:
        logger.debug("yfinance: %d rows for %s (%s)", len(df), symbol, interval)
        return df

    logger.warning("No data found for %s (%s)", symbol, interval)
    return None


def load_universe(
    symbols: list[str],
    interval: str = "15m",
    start: Optional[date] = None,
    end: Optional[date] = None,
) -> dict[str, pd.DataFrame]:
    """Load data for all symbols. Returns dict of symbol → DataFrame (skips failures)."""
    result = {}
    for sym in symbols:
        df = load_ohlcv(sym, interval, start, end)
        if df is not None and len(df) >= 60:
            result[sym] = df
    logger.info("Loaded %d/%d symbols", len(result), len(symbols))
    return result


# ---------------------------------------------------------------------------
# Source implementations
# ---------------------------------------------------------------------------

def _load_from_csv(symbol: str, interval: str) -> Optional[pd.DataFrame]:
    """
    Look for SYMBOL.csv or SYMBOL_15m.csv in DATA_CACHE_DIR.
    Accepts standard Kaggle format: Date/Datetime, Open, High, Low, Close, Volume.
    """
    candidates = [
        DATA_CACHE_DIR / f"{symbol}_{interval}.csv",
        DATA_CACHE_DIR / f"{symbol}.csv",
        DATA_CACHE_DIR / f"{symbol.upper()}.csv",
    ]
    for path in candidates:
        if path.exists():
            try:
                df = pd.read_csv(path)
                # Normalise date column name
                date_col = next(
                    (c for c in df.columns if c.lower() in ("date", "datetime", "timestamp")),
                    None,
                )
                if date_col is None:
                    continue
                df[date_col] = pd.to_datetime(df[date_col])
                df.set_index(date_col, inplace=True)
                df.index.name = "Datetime"
                # Normalise column names
                rename = {}
                for col in df.columns:
                    lower = col.lower()
                    if lower in ("open", "high", "low", "close", "volume"):
                        rename[col] = lower.capitalize()
                df.rename(columns=rename, inplace=True)
                df = df[["Open", "High", "Low", "Close", "Volume"]].apply(
                    pd.to_numeric, errors="coerce"
                ).dropna()
                df.sort_index(inplace=True)
                return df
            except Exception as exc:
                logger.warning("CSV load failed for %s: %s", path, exc)
    return None


def _load_from_jugaad(
    symbol: str,
    start: date,
    end: date,
) -> Optional[pd.DataFrame]:
    try:
        from jugaad_data.nse import stock_df  # type: ignore
        df = stock_df(symbol=symbol, from_date=start, to_date=end, series="EQ")
        if df is None or df.empty:
            return None
        df = df[["OPEN", "HIGH", "LOW", "CLOSE", "VOLUME"]].copy()
        df.columns = ["Open", "High", "Low", "Close", "Volume"]
        df.index = pd.to_datetime(df.index)
        df.sort_index(inplace=True)
        return df.apply(pd.to_numeric, errors="coerce").dropna()
    except ImportError:
        return None
    except Exception as exc:
        logger.debug("jugaad-data failed for %s: %s", symbol, exc)
        return None


def _load_from_yfinance(
    symbol: str,
    interval: str,
    start: date,
    end: date,
) -> Optional[pd.DataFrame]:
    ticker = symbol if symbol.startswith("^") else f"{symbol}.NS"
    # yfinance 15m is limited to 60 days
    if interval == "15m":
        start = max(start, date.today() - timedelta(days=59))
    try:
        df = yf.download(
            ticker,
            start=start.isoformat(),
            end=end.isoformat(),
            interval=interval,
            progress=False,
            auto_adjust=True,
        )
        if df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index = pd.to_datetime(df.index)
        df = df[["Open", "High", "Low", "Close", "Volume"]].apply(
            pd.to_numeric, errors="coerce"
        ).dropna()
        df.sort_index(inplace=True)
        return df
    except Exception as exc:
        logger.debug("yfinance failed for %s: %s", symbol, exc)
        return None


def _slice(df: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Filter DataFrame to [start, end] date range."""
    mask = (df.index.date >= start) & (df.index.date <= end)
    return df[mask]
