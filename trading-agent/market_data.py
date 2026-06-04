"""
market_data.py — Historical candle fetching and technical indicator computation.

Uses yfinance for OHLCV data and the `ta` library for indicators.
NSE symbols require the ".NS" suffix for yfinance (e.g. "RELIANCE.NS").
"""

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import yfinance as yf
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import MACD, EMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands
from zoneinfo import ZoneInfo

import config

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")

# NSE/BSE share the same holiday calendar (XBOM = Bombay Stock Exchange)
_nse_calendar = xcals.get_calendar("XBOM")

# Consecutive yfinance failures per symbol (reset on success)
_yfinance_failures: dict[str, int] = {}

# Optional Kite client — set via set_kite_client() after authentication
_kite_client = None

# Re-entry guards — refreshed at the start of each scan_universe call.
# Maps symbol → {"exit_timestamp": str, "exit_price": float, "count": int}
# count = number of times symbol was traded today.
_exit_map: dict[str, dict] = {}

COOLDOWN_MINUTES: int = 30       # hard block after any exit
PRICE_GATE_ATR: float = 0.5      # min price move (× ATR) needed to re-enter after cooldown
MAX_ENTRIES_PER_SYMBOL: int = 3  # safety net: never trade same stock more than 3× per day

# VIX-adaptive ATR multiplier for stop-loss sizing.
# Set by set_vix_level() before each scan so _score_candidate can use it.
# Wider stops when the market is volatile — prevents being stopped out on normal noise.
_atr_sl_multiplier: float = 1.5   # default: 1.5× ATR

# Sectors to skip this session, populated from latest strategy_notes.json.
# Updated at the start of each scan_universe call.
_avoided_sectors: set = set()

# ---------------------------------------------------------------------------
# Signal weights — loaded from signal_weights.json, updated by learning.py
# ---------------------------------------------------------------------------
_SIGNAL_WEIGHTS_FILE = Path("signal_weights.json")

_DEFAULT_WEIGHTS: dict = {
    "bb_touch": 1.0, "stoch_crossover": 1.0, "stoch_oversold": 1.0,
    "rsi_lt30": 1.0, "rsi_30_40": 1.0, "rsi_40_45": 1.0,
    "macd_bullish": 1.0, "below_vwap": 1.0, "ema_bullish": 1.0,
    "vol_gt2x": 1.0, "vol_1_5_2x": 1.0, "daily_bullish": 1.0,
}


def _load_signal_weights() -> dict:
    if not _SIGNAL_WEIGHTS_FILE.exists():
        return dict(_DEFAULT_WEIGHTS)
    try:
        data = json.loads(_SIGNAL_WEIGHTS_FILE.read_text())
        # Merge — any missing key falls back to 1.0
        return {k: float(data.get(k, 1.0)) for k in _DEFAULT_WEIGHTS}
    except Exception as exc:
        logger.warning("signal_weights.json load failed (%s) — using defaults", exc)
        return dict(_DEFAULT_WEIGHTS)


_signal_weights: dict = _load_signal_weights()


def reload_signal_weights() -> None:
    """Called by learning.py after updating signal_weights.json."""
    global _signal_weights
    _signal_weights = _load_signal_weights()
    logger.info("Signal weights reloaded: %s", _signal_weights)


def set_vix_level(vix: Optional[float]) -> None:
    """
    Update the ATR multiplier used for SL sizing based on current India VIX.
    Call this before scan_universe so every candidate gets the right stop width.

    VIX <  14  → 1.2× ATR  (calm market, tighter stops fine)
    VIX 14-18  → 1.5× ATR  (normal volatility)
    VIX 18-22  → 1.75× ATR (elevated: give more room)
    VIX >= 22  → 2.0× ATR  (high fear: wide stops, but VIX>=25 → no new entries anyway)
    """
    global _atr_sl_multiplier
    if vix is None:
        return
    if vix < 14:
        _atr_sl_multiplier = 1.2
    elif vix < 18:
        _atr_sl_multiplier = 1.5
    elif vix < 22:
        _atr_sl_multiplier = 1.75
    else:
        _atr_sl_multiplier = 2.0
    logger.info("ATR SL multiplier set to %.2f× (VIX=%.1f)", _atr_sl_multiplier, vix)

# yfinance interval → Kite interval
_KITE_INTERVAL = {
    "1m":  "minute",
    "5m":  "5minute",
    "15m": "15minute",
    "30m": "30minute",
    "1h":  "60minute",
    "1d":  "day",
}


def set_kite_client(client) -> None:
    """Register the authenticated KiteClient so market_data uses it for candles."""
    global _kite_client
    _kite_client = client
    logger.info("market_data: Kite client registered — will use Kite for OHLCV data")


def is_fo_expiry_day() -> bool:
    """
    Return True if today is NSE F&O monthly expiry.
    Normally the last Thursday of the month; if that day is a market holiday,
    expiry rolls back to the nearest previous trading day.
    """
    from calendar import monthcalendar, THURSDAY
    today = datetime.now(IST).date()
    cal = monthcalendar(today.year, today.month)
    thursdays = [week[THURSDAY] for week in cal if week[THURSDAY] != 0]
    if not thursdays:
        return False
    last_thu = today.replace(day=max(thursdays))
    # Roll back to previous trading session if last Thursday is a holiday
    candidate = last_thu
    for _ in range(5):
        if _nse_calendar.is_session(candidate.isoformat()):
            break
        candidate -= timedelta(days=1)
    return today == candidate


def is_market_open_today() -> bool:
    """
    Return True if today is a trading day on NSE/BSE.
    Accounts for weekends AND all Indian market holidays.
    Uses the exchange_calendars XBOM calendar (same holidays as NSE).
    """
    today = datetime.now(IST).date().isoformat()  # "YYYY-MM-DD"
    try:
        result = _nse_calendar.is_session(today)
        logger.debug("Market open today (%s): %s", today, result)
        return bool(result)
    except Exception as exc:
        logger.warning("is_market_open_today error: %s — assuming open", exc)
        return True  # fail open: better to check and skip than miss a trading day


def next_trading_day() -> str:
    """Return the next trading session date as YYYY-MM-DD string."""
    today = datetime.now(IST).date().isoformat()
    try:
        nxt = _nse_calendar.next_session(today)
        return str(nxt.date())
    except Exception:
        return ""
MAX_CONSECUTIVE_FAILURES = 3


def _fetch_from_kite(symbol: str, interval: str, days: int) -> Optional[pd.DataFrame]:
    """
    Fetch candles from Kite historical data API.
    Returns a normalised DataFrame or None if unavailable.
    """
    if _kite_client is None:
        return None

    kite_interval = _KITE_INTERVAL.get(interval, "15minute")
    raw = _kite_client.get_historical_data(symbol, kite_interval, days)
    if not raw:
        return None

    try:
        first = raw[0]
        if isinstance(first, (list, tuple)):
            # [[datetime_str, open, high, low, close, volume], ...]
            df = pd.DataFrame(raw, columns=["Datetime", "Open", "High", "Low", "Close", "Volume"])
        elif isinstance(first, dict):
            df = pd.DataFrame(raw)
            df.rename(columns={
                "date": "Datetime", "open": "Open", "high": "High",
                "low": "Low",  "close": "Close", "volume": "Volume",
            }, inplace=True)
        else:
            return None

        df["Datetime"] = pd.to_datetime(df["Datetime"])
        df.set_index("Datetime", inplace=True)
        df = df[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce").dropna()
        logger.debug("Kite: %d candles for %s", len(df), symbol)
        return df

    except Exception as exc:
        logger.warning("Kite candle parse failed for %s: %s", symbol, exc)
        return None


def _fetch_from_yfinance(symbol: str, interval: str, days: int) -> Optional[pd.DataFrame]:
    """
    Fetch candles from yfinance (15–20 min delayed fallback).
    Returns None after MAX_CONSECUTIVE_FAILURES consecutive failures.
    """
    ticker = symbol if symbol.startswith("^") else f"{symbol}.NS"
    end = datetime.now(IST)
    start = end - timedelta(days=days)

    try:
        df: pd.DataFrame = yf.download(
            ticker,
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            interval=interval,
            progress=False,
            auto_adjust=True,
        )
        if df.empty:
            raise ValueError(f"yfinance returned empty DataFrame for {ticker}")

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df.index = pd.to_datetime(df.index)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()

        _yfinance_failures[symbol] = 0
        logger.debug("yfinance: %d candles for %s (delayed fallback)", len(df), symbol)
        return df

    except Exception as exc:
        _yfinance_failures[symbol] = _yfinance_failures.get(symbol, 0) + 1
        failures = _yfinance_failures[symbol]
        if failures >= MAX_CONSECUTIVE_FAILURES:
            logger.error(
                "yfinance failed %d consecutive times for %s: %s — skipping symbol",
                failures, symbol, exc,
            )
            return None
        logger.warning("yfinance error for %s (attempt %d): %s", symbol, failures, exc)
        return None


def fetch_candles(
    symbol: str,
    interval: str = config.CANDLE_INTERVAL,
    days: int = config.LOOKBACK_DAYS,
) -> Optional[pd.DataFrame]:
    """
    Fetch OHLCV candles for *symbol*.

    Tries Kite historical data first (real-time, already authenticated).
    Falls back to yfinance if Kite is unavailable or returns no data.
    Returns a DataFrame with columns: Open, High, Low, Close, Volume.
    """
    # Always use yfinance for candle data. The Kite MCP session is a single
    # persistent connection not safe for concurrent access from the scanner's
    # ThreadPoolExecutor — parallel get_historical_data calls corrupt anyio
    # cancel scopes and crash the session. Kite is reserved for sequential
    # calls only (portfolio, orders, quotes).
    return _fetch_from_yfinance(symbol, interval, days)


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical indicators to an OHLCV DataFrame.

    Added columns:
        RSI_14, MACD_line, MACD_signal, MACD_hist,
        EMA_20, EMA_50, BB_upper, BB_mid, BB_lower,
        ATR_14, Stoch_K, Stoch_D, VWAP, Volume_MA_20
    """
    df = df.copy()
    close = df["Close"]
    high = df["High"]
    low = df["Low"]

    # RSI
    df["RSI_14"] = RSIIndicator(close=close, window=14).rsi()

    # MACD (fast=12, slow=26, signal=9)
    macd = MACD(close=close, window_slow=26, window_fast=12, window_sign=9)
    df["MACD_line"] = macd.macd()
    df["MACD_signal"] = macd.macd_signal()
    df["MACD_hist"] = macd.macd_diff()

    # EMAs
    df["EMA_20"] = EMAIndicator(close=close, window=20).ema_indicator()
    df["EMA_50"] = EMAIndicator(close=close, window=50).ema_indicator()

    # Bollinger Bands (20-period, 2 std)
    bb = BollingerBands(close=close, window=20, window_dev=2)
    df["BB_upper"] = bb.bollinger_hband()
    df["BB_mid"]   = bb.bollinger_mavg()
    df["BB_lower"] = bb.bollinger_lband()

    # ATR (14-period) — used for stop sizing
    df["ATR_14"] = AverageTrueRange(high=high, low=low, close=close, window=14).average_true_range()

    # Stochastic (14, 3) — %K and %D
    stoch = StochasticOscillator(high=high, low=low, close=close, window=14, smooth_window=3)
    df["Stoch_K"] = stoch.stoch()
    df["Stoch_D"] = stoch.stoch_signal()

    # VWAP — resets each trading day (intraday) or cumulative (daily)
    tp = (high + low + close) / 3
    if hasattr(df.index, "normalize"):
        date_key = df.index.normalize()
        df["VWAP"] = (
            (tp * df["Volume"]).groupby(date_key).cumsum()
            / df["Volume"].groupby(date_key).cumsum().replace(0, np.nan)
        )
    else:
        df["VWAP"] = (
            (tp * df["Volume"]).cumsum()
            / df["Volume"].cumsum().replace(0, np.nan)
        )

    # Volume moving average
    df["Volume_MA_20"] = df["Volume"].rolling(window=20).mean()

    return df


def get_nifty_trend() -> str:
    """
    Fetch Nifty 50 (^NSEI) and determine overall market trend.

    Returns:
        "bullish"  — EMA20 > EMA50 AND 3+ of last 5 candles are green
        "bearish"  — EMA20 < EMA50 AND 3+ of last 5 candles are red
        "neutral"  — mixed signals
    """
    try:
        df = fetch_candles("^NSEI", interval=config.CANDLE_INTERVAL, days=5)
        if df is None or len(df) < 2:
            logger.warning("Could not fetch Nifty data — defaulting to neutral")
            return "neutral"

        df = compute_indicators(df)
        last = df.iloc[-1]
        ema20 = last.get("EMA_20")
        ema50 = last.get("EMA_50")

        if pd.isna(ema20) or pd.isna(ema50):
            return "neutral"

        last5 = df.tail(5)
        green = int((last5["Close"] > last5["Open"]).sum())
        red = 5 - green

        if float(ema20) > float(ema50) and green >= 3:
            return "bullish"
        if float(ema20) < float(ema50) and red >= 3:
            return "bearish"
        return "neutral"

    except Exception as exc:
        logger.warning("get_nifty_trend error: %s — defaulting to neutral", exc)
        return "neutral"


def get_india_vix() -> dict:
    """
    Fetch India VIX (^INDIAVIX) and return level + interpretation.
    VIX < 13: complacency  13–16: calm  16–20: normal  20–25: elevated  25+: fear
    """
    try:
        df = _fetch_from_yfinance("^INDIAVIX", "1d", 5)
        if df is None or df.empty:
            return {"level": None, "interpretation": "unknown"}
        vix = float(df["Close"].iloc[-1])
        prev = float(df["Close"].iloc[-2]) if len(df) >= 2 else vix
        change_pct = round((vix - prev) / prev * 100, 2) if prev > 0 else 0.0
        if vix < 13:
            interp = "very_low"
        elif vix < 16:
            interp = "low"
        elif vix < 20:
            interp = "normal"
        elif vix < 25:
            interp = "elevated"
        else:
            interp = "high"
        logger.debug("India VIX: %.2f (%s)", vix, interp)
        return {"level": round(vix, 2), "change_pct": change_pct, "interpretation": interp}
    except Exception as exc:
        logger.debug("get_india_vix failed: %s", exc)
        return {"level": None, "interpretation": "unknown"}


def get_ltp(symbol: str) -> float:
    """
    Fetch the last-traded price via yfinance fast_info.
    Used as a fallback when Kite MCP is unavailable (e.g. outage).
    Returns 0.0 on failure — callers must handle that.
    """
    try:
        ticker = symbol if symbol.startswith("^") else f"{symbol}.NS"
        info = yf.Ticker(ticker).fast_info
        price = float(info.last_price or 0)
        if price > 0:
            logger.debug("yfinance LTP %s = ₹%.2f", symbol, price)
        return price
    except Exception as exc:
        logger.warning("get_ltp(%s) failed: %s", symbol, exc)
        return 0.0


def get_sector_performance() -> dict:
    """
    Return today's intraday % change (open-to-current) for key NSE sector indices.
    Uses 30-minute candles so the change reflects actual today's move, not yesterday's close.
    """
    sector_tickers = {
        "IT":      "^CNXIT",
        "Banking": "^NSEBANK",
        "Pharma":  "^CNXPHARMA",
        "Auto":    "^CNXAUTO",
        "Energy":  "^CNXENERGY",
        "FMCG":    "^CNXFMCG",
        "Metal":   "^CNXMETAL",
        "Realty":  "^CNXREALTY",
    }

    def _fetch_one(item):
        sector, ticker = item
        try:
            df = _fetch_from_yfinance(ticker, "30m", 2)
            if df is None or df.empty:
                return sector, None
            today_date = datetime.now(IST).date()
            today_df = df[[d.date() == today_date for d in df.index]]
            if not today_df.empty:
                day_open    = float(today_df["Open"].iloc[0])
                day_current = float(today_df["Close"].iloc[-1])
                change = round((day_current - day_open) / day_open * 100, 2) if day_open > 0 else 0.0
            elif len(df) >= 2:
                # Pre-market or holiday fallback: use close-over-close
                change = round(
                    (float(df["Close"].iloc[-1]) - float(df["Close"].iloc[-2]))
                    / float(df["Close"].iloc[-2]) * 100, 2
                )
            else:
                return sector, None
            trend = "up" if change > 0.3 else "down" if change < -0.3 else "flat"
            return sector, {"change_pct": change, "trend": trend}
        except Exception:
            return sector, None

    result = {}
    try:
        with ThreadPoolExecutor(max_workers=8, thread_name_prefix="sector") as pool:
            for sector, data in pool.map(_fetch_one, sector_tickers.items()):
                if data is not None:
                    result[sector] = data
    except RuntimeError:
        pass  # interpreter shutting down — return whatever we have
    return result


def get_daily_trend(symbol: str) -> str:
    """
    Fetch 30 days of daily candles and determine the macro trend for a symbol.
    Returns "bullish", "bearish", or "neutral".
    Used as a multi-timeframe filter before allowing intraday entries.
    """
    try:
        df = _fetch_from_yfinance(symbol, "1d", 60)
        if df is None or len(df) < 20:
            return "neutral"
        df = compute_indicators(df)
        last = df.iloc[-1]
        ema20 = last.get("EMA_20")
        ema50 = last.get("EMA_50")
        rsi = last.get("RSI_14", 50)
        if pd.isna(ema20) or pd.isna(ema50):
            return "neutral"
        if float(ema20) > float(ema50) and float(rsi) > 45:
            return "bullish"
        if float(ema20) < float(ema50) and float(rsi) < 55:
            return "bearish"
        return "neutral"
    except Exception as exc:
        logger.debug("get_daily_trend failed for %s: %s", symbol, exc)
        return "neutral"


def _score_candidate(symbol: str, df: pd.DataFrame) -> Optional[dict]:
    """
    Score a long-only candidate using Bollinger+Stochastic as primary signals,
    confirmed by RSI, MACD, VWAP, EMA, and volume.

    Primary signals (each worth 3 pts):
      - BB lower band touch (mean reversion setup)
      - Stochastic %K/%D bullish crossover in oversold zone

    Supporting signals (1-2 pts each):
      - RSI < 40 oversold
      - MACD bullish crossover
      - Price at/below VWAP (institutional support)
      - EMA20 > EMA50 (daily uptrend context)
      - Volume surge

    Minimum score of MIN_ENTRY_SCORE (4) required — below that returns None.
    Long-only: never returns direction="sell".
    """
    if df is None or len(df) < 55:
        return None

    last = df.iloc[-1]
    prev = df.iloc[-2]

    close     = float(last["Close"])

    # Skip stocks in free fall — already down >5% intraday (likely news-driven, not a bounce)
    try:
        today = datetime.now(IST).date()
        today_candles = df[[d.date() == today for d in df.index]]
        if not today_candles.empty:
            day_open = float(today_candles.iloc[0]["Open"])
            if day_open > 0 and (close - day_open) / day_open < -0.05:
                return None
    except Exception:
        pass
    volume    = last.get("Volume")
    vol_ma    = last.get("Volume_MA_20")
    rsi       = last.get("RSI_14")
    macd_line = last.get("MACD_line")
    macd_sig  = last.get("MACD_signal")
    p_macd    = prev.get("MACD_line")
    p_macd_s  = prev.get("MACD_signal")
    ema20     = last.get("EMA_20")
    ema50     = last.get("EMA_50")
    bb_lower  = last.get("BB_lower")
    bb_mid    = last.get("BB_mid")
    atr       = last.get("ATR_14")
    stoch_k   = last.get("Stoch_K")
    stoch_d   = last.get("Stoch_D")
    p_stoch_k = prev.get("Stoch_K")
    p_stoch_d = prev.get("Stoch_D")
    vwap      = last.get("VWAP")

    # Volume is mandatory — no thin-market trades
    if pd.isna(volume) or pd.isna(vol_ma) or float(vol_ma) == 0:
        return None
    vol_ratio = float(volume) / float(vol_ma)
    if vol_ratio < 1.2:
        return None

    # --- Re-entry guard: cooldown + price gate ---
    exit_info = _exit_map.get(symbol)
    if exit_info:
        try:
            exit_ts = datetime.fromisoformat(exit_info["exit_timestamp"])
            if exit_ts.tzinfo is None:
                exit_ts = exit_ts.replace(tzinfo=IST)
            elapsed_min = (datetime.now(IST) - exit_ts).total_seconds() / 60

            # Hard cooldown: must wait 30 min after any exit
            if elapsed_min < COOLDOWN_MINUTES:
                logger.debug("COOLDOWN: %s exited %.0f min ago (need %d) — skipping",
                             symbol, elapsed_min, COOLDOWN_MINUTES)
                return None

            # Price gate: price must have moved ≥ 0.5 ATR from last exit
            if not pd.isna(atr) and float(atr) > 0:
                price_move = abs(close - exit_info["exit_price"])
                min_move = PRICE_GATE_ATR * float(atr)
                if price_move < min_move:
                    logger.debug(
                        "PRICE GATE: %s moved ₹%.2f since exit (need ≥ ₹%.2f) — skipping",
                        symbol, price_move, min_move,
                    )
                    return None
        except Exception as exc:
            logger.warning("Re-entry guard failed for %s: %s", symbol, exc)

    score = 0.0
    bb_signal = False
    stoch_signal = False
    w = _signal_weights  # module-level, updated by learning cycle

    # --- Primary signal 1: Bollinger lower band reversion ---
    if not pd.isna(bb_lower) and close <= float(bb_lower) * 1.002:
        score += 3 * w.get("bb_touch", 1.0)
        bb_signal = True

    # --- Primary signal 2: Stochastic bullish crossover in oversold zone ---
    stoch_vals = [stoch_k, stoch_d, p_stoch_k, p_stoch_d]
    if not any(pd.isna(v) for v in stoch_vals):
        k, d, pk, prev_d = float(stoch_k), float(stoch_d), float(p_stoch_k), float(p_stoch_d)
        if k < 35 and pk < prev_d and k > d:   # crossover while oversold
            score += 3 * w.get("stoch_crossover", 1.0)
            stoch_signal = True
        elif k < 20:                          # deeply oversold — partial credit
            score += 1 * w.get("stoch_oversold", 1.0)

    # Need at least one primary signal
    if not bb_signal and not stoch_signal:
        return None

    # --- Supporting: RSI oversold ---
    if not pd.isna(rsi):
        r = float(rsi)
        if r < 30:
            score += 3 * w.get("rsi_lt30", 1.0)
        elif r < 40:
            score += 2 * w.get("rsi_30_40", 1.0)
        elif r < 45:
            score += 1 * w.get("rsi_40_45", 1.0)

    # --- Supporting: MACD bullish crossover ---
    macd_vals = [macd_line, macd_sig, p_macd, p_macd_s]
    macd_cross_bull = False
    if not any(pd.isna(v) for v in macd_vals):
        if float(p_macd) < float(p_macd_s) and float(macd_line) > float(macd_sig):
            score += 2 * w.get("macd_bullish", 1.0)
            macd_cross_bull = True

    # --- Supporting: price at/below VWAP (institutional buy zone) ---
    if not pd.isna(vwap) and float(vwap) > 0:
        if close <= float(vwap) * 1.003:
            score += 1 * w.get("below_vwap", 1.0)

    # --- Supporting: EMA trend ---
    if not any(pd.isna(v) for v in [ema20, ema50]):
        if float(ema20) > float(ema50):
            score += 1 * w.get("ema_bullish", 1.0)

    # --- Supporting: volume surge ---
    if vol_ratio > 2.0:
        score += 2 * w.get("vol_gt2x", 1.0)
    elif vol_ratio > 1.5:
        score += 1 * w.get("vol_1_5_2x", 1.0)

    # Minimum score gate — weak setups never reach Claude
    if score < config.MIN_ENTRY_SCORE:
        return None

    # Stop-loss: ATR-based (VIX-adaptive) refined by recent swing low structure.
    # Preference: swing low is more meaningful than arbitrary ATR distance for mean reversion
    # because it's the level that *invalidates* the setup if breached.
    # Fallback to pure ATR when swing low is too close (< 0.5× ATR from entry).
    atr_mult = _atr_sl_multiplier
    if not pd.isna(atr) and float(atr) > 0:
        atr_sl      = round(close - atr_mult * float(atr), 2)
        sl_distance = atr_mult * float(atr)
        stop_loss   = atr_sl

        try:
            swing_low    = float(df.tail(5)["Low"].min())
            structure_sl = round(swing_low * 0.998, 2)       # 0.2% buffer below swing low
            min_distance = 0.5 * float(atr)                  # never allow stop < 0.5× ATR
            if (structure_sl > atr_sl                         # structure is tighter (higher price)
                    and structure_sl < close                  # must be below current price
                    and (close - structure_sl) >= min_distance):
                stop_loss   = structure_sl
                sl_distance = close - stop_loss
        except Exception:
            pass

        target = round(close + 1.5 * sl_distance, 2)         # always 1.5:1 reward-to-risk
    else:
        atr_mult  = 0.0   # flag: ATR unavailable, fell back to flat %
        stop_loss = round(close * 0.98, 2)
        target    = round(close * 1.03, 2)

    return {
        "symbol":       symbol,
        "score":        score,
        "direction":    "buy",
        "rsi":          round(float(rsi), 1) if not pd.isna(rsi) else 50.0,
        "macd_cross":   "bullish" if macd_cross_bull else "neutral",
        "ema_trend":    "bullish" if (not pd.isna(ema20) and not pd.isna(ema50) and float(ema20) > float(ema50)) else "bearish",
        "bb_signal":    bb_signal,
        "stoch_k":      round(float(stoch_k), 1) if not pd.isna(stoch_k) else 50.0,
        "stoch_signal": stoch_signal,
        "volume_ratio": round(vol_ratio, 2),
        "close":        close,
        "vwap":         round(float(vwap), 2) if not pd.isna(vwap) else None,
        "atr":          round(float(atr), 2) if not pd.isna(atr) else None,
        "atr_multiplier": atr_mult,
        "stop_loss":    stop_loss,
        "target":       target,
    }


def _load_avoided_sectors_from_notes() -> set:
    """
    Parse the latest strategy_notes.json for sectors marked 'avoid'.
    Only applies notes from today or yesterday — stale notes are ignored.
    """
    try:
        path = Path("strategy_notes.json")
        if not path.exists():
            return set()
        with path.open() as fh:
            notes = json.load(fh)
        if not notes:
            return set()
        latest = notes[-1]
        note_date_str = latest.get("date", "")
        if note_date_str:
            note_date = date.fromisoformat(note_date_str)
            if (datetime.now(IST).date() - note_date).days > 1:
                return set()
        sector_notes = latest.get("sector_notes", {})
        return {s for s, note in sector_notes.items() if "avoid" in str(note).lower()}
    except Exception:
        return set()


def _refresh_exit_map() -> None:
    """
    Rebuild _exit_map from today's journal exits.
    Called once at the start of each scan_universe so all threads share a
    consistent snapshot (reads are safe without a lock under CPython GIL).
    """
    global _exit_map
    try:
        import journal as _j
        exits = _j.get_today_exits()
        result: dict[str, dict] = {}
        for t in exits:
            sym = t["symbol"]
            if sym not in result:
                result[sym] = {
                    "exit_timestamp": t["exit_timestamp"],
                    "exit_price": float(t["exit_price"] or 0),
                    "count": 0,
                }
            # Keep latest exit timestamp/price; accumulate count
            if t["exit_timestamp"] > result[sym]["exit_timestamp"]:
                result[sym]["exit_timestamp"] = t["exit_timestamp"]
                result[sym]["exit_price"] = float(t["exit_price"] or 0)
            result[sym]["count"] += 1
        _exit_map = result
    except Exception as exc:
        logger.warning("Could not refresh exit map: %s", exc)
        _exit_map = {}


def _scan_one(symbol: str) -> Optional[dict]:
    """Fetch, compute indicators, score, and apply multi-timeframe filter for one symbol."""
    try:
        # Skip sectors the learning cycle flagged for avoidance
        symbol_sector = config.SECTOR_MAP.get(symbol)
        if symbol_sector and symbol_sector in _avoided_sectors:
            logger.debug("Sector avoidance (learning): skipping %s (%s)", symbol, symbol_sector)
            return None

        df = fetch_candles(symbol)
        if df is None:
            return None
        df = compute_indicators(df)
        candidate = _score_candidate(symbol, df)
        if candidate is None:
            return None

        # Multi-timeframe: check daily trend alignment (long-only, so direction is always "buy")
        daily_trend = get_daily_trend(symbol)
        candidate["daily_trend"] = daily_trend

        if daily_trend == "bullish":
            candidate["score"] += 1 * _signal_weights.get("daily_bullish", 1.0)
        # bearish daily is neutral for mean reversion: stock is oversold precisely because of it

        return candidate
    except Exception as exc:
        logger.warning("scan_universe: error processing %s: %s", symbol, exc)
        return None


def scan_universe(
    symbols: list[str] = config.STOCK_UNIVERSE,
    top_n: int = 10,
    workers: int = 10,
) -> list[dict]:
    """
    Scan the stock universe in parallel and return the top_n candidates by score.
    Uses ThreadPoolExecutor so all 50 symbols are fetched concurrently.
    """
    global _avoided_sectors
    _refresh_exit_map()
    _avoided_sectors = _load_avoided_sectors_from_notes()
    # Reset per-symbol failure counters so temporarily unavailable stocks get retried each scan
    _yfinance_failures.clear()
    if _avoided_sectors:
        logger.info("Sector avoidance active (learning notes): %s", _avoided_sectors)
    candidates = []
    try:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="scan") as pool:
            futures = {pool.submit(_scan_one, sym): sym for sym in symbols}
            for future in as_completed(futures):
                result = future.result()
                if result:
                    candidates.append(result)
    except RuntimeError:
        pass  # interpreter shutting down — return empty

    candidates.sort(key=lambda x: x["score"], reverse=True)
    top = candidates[:top_n]
    logger.info(
        "Universe scan complete — %d/%d candidates passed, top %d selected",
        len(candidates), len(symbols), len(top),
    )
    return top
