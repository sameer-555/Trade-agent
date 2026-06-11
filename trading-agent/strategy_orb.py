"""
strategy_orb.py — Opening Range Breakout (ORB) for NSE large-cap intraday.

Opening range: first 30 min (9:15–9:44 IST) = up to 6 × 5-min candles.
Entry trigger: a completed 5-min candle closes ABOVE the range high with volume ≥ 1.5×.
Long-only. Stop: just below opening range low. Target: entry + 2 × range width (2:1 R:R).

Complements mean reversion: fires on trend/gap days when BB+RSI setups fail or are absent.
Only active between 9:45am and noon. Day classification in main.py gates when this runs.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Optional, Union
from zoneinfo import ZoneInfo

import pandas as pd

import config
import market_data as md

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")

_MIN_RANGE_CANDLES = 4   # need at least 4 of 6 opening candles to trust the range


def compute_opening_range(df: pd.DataFrame) -> Optional[dict]:
    """
    Extract today's 9:15–9:44 opening range from the candle DataFrame.
    Returns {"high", "low", "width", "candles"} or None if insufficient data.
    """
    try:
        today = datetime.now(IST).date()
        today_df = df[[d.date() == today for d in df.index]]
        if today_df.empty:
            return None

        range_cutoff = datetime.now(IST).replace(hour=9, minute=44, second=59, microsecond=0)
        range_df = today_df[today_df.index <= range_cutoff]

        if len(range_df) < _MIN_RANGE_CANDLES:
            return None

        high = float(range_df["High"].max())
        low  = float(range_df["Low"].min())
        return {"high": high, "low": low, "width": round(high - low, 2), "candles": len(range_df)}
    except Exception as exc:
        logger.debug("compute_opening_range failed: %s", exc)
        return None


def _score_orb_candidate(symbol: str, df: pd.DataFrame) -> Union[dict, str]:
    """
    Score a single ORB breakout candidate.
    Returns a candidate dict on success, or a rejection reason string.
    """
    if symbol in config.ORB_BLACKLIST:
        return "orb_blacklisted"

    if df is None or len(df) < 30:
        return "insufficient_data"

    now_ist = datetime.now(IST)

    # Only fire after opening range is complete
    if now_ist.hour < 9 or (now_ist.hour == 9 and now_ist.minute < 45):
        return "range_not_ready"

    # Cut off at noon — stale breakouts lose edge in afternoon
    if now_ist.hour >= config.ORB_ENTRY_CUTOFF_HOUR:
        return "orb_time_cutoff"

    orb = compute_opening_range(df)
    if orb is None:
        return "no_opening_range"

    if len(df) < 2:
        return "insufficient_data"

    # Use last COMPLETED candle for all signals (same reasoning as mean reversion fix)
    last = df.iloc[-2]
    close  = float(last["Close"])
    volume = float(last.get("Volume", 0))
    vol_ma = float(last.get("Volume_MA_20", 0))
    rsi    = float(last.get("RSI_14", 50))
    atr    = last.get("ATR_14")
    vwap   = last.get("VWAP")
    ema20  = last.get("EMA_20")
    ema50  = last.get("EMA_50")
    stk    = last.get("Stoch_K")

    # Must have closed above the opening range high
    if close <= orb["high"]:
        return "no_orb_breakout"

    # Range must be wide enough to signal a real trend day
    if orb["low"] <= 0:
        return "invalid_range"
    range_width_pct = (orb["width"] / orb["low"]) * 100
    if range_width_pct < config.ORB_MIN_RANGE_WIDTH_PCT:
        return f"range_too_narrow({range_width_pct:.2f}%<{config.ORB_MIN_RANGE_WIDTH_PCT}%)"

    # Volume confirmation on breakout candle
    if vol_ma <= 0:
        return "no_volume_data"
    vol_ratio = volume / vol_ma
    if vol_ratio < config.ORB_MIN_VOLUME_RATIO:
        return f"orb_low_volume({vol_ratio:.2f}x)"

    # Don't chase overbought breakouts
    if rsi > config.ORB_MAX_RSI:
        return f"orb_overbought(RSI={rsi:.1f})"

    # Don't enter stale breakouts (price already extended >1% above range high)
    extension_pct = (close - orb["high"]) / orb["high"] * 100
    if extension_pct > 1.0:
        return f"orb_too_extended({extension_pct:.2f}%)"

    # Stop: tighter of (just below range low, or ATR-based)
    structure_sl = round(orb["low"] * 0.998, 2)
    if not pd.isna(atr) and float(atr) > 0:
        atr_sl    = round(close - 1.5 * float(atr), 2)
        stop_loss = max(structure_sl, atr_sl)
    else:
        stop_loss = structure_sl

    if stop_loss >= close:
        return "invalid_stop"

    # Target: 2× range width above entry (2:1 R:R minimum)
    target = round(close + 2.0 * orb["width"], 2)
    if (target - close) / close < 0.005:
        return f"target_too_small({(target-close)/close*100:.2f}%)"

    # Score — starts higher than MR base since every ORB candidate already passed more gates
    score = 6.0

    if vol_ratio >= 2.5:
        score += 3
    elif vol_ratio >= 2.0:
        score += 2
    elif vol_ratio >= 1.5:
        score += 1

    if 45 <= rsi <= 65:
        score += 1   # ideal momentum zone

    if not pd.isna(vwap) and float(vwap) > 0 and close > float(vwap):
        score += 1   # price above VWAP = institutional support

    if not pd.isna(ema20) and not pd.isna(ema50) and float(ema20) > float(ema50):
        score += 1   # EMA trend aligned

    if range_width_pct >= 1.0:
        score += 1   # wide range = strong trend day conviction

    return {
        "symbol":         symbol,
        "score":          score,
        "strategy_type":  "orb",
        "direction":      "buy",
        "rsi":            round(rsi, 1),
        "macd_cross":     "neutral",
        "ema_trend":      "bullish" if (not pd.isna(ema20) and not pd.isna(ema50)
                                        and float(ema20) > float(ema50)) else "bearish",
        "bb_signal":      False,
        "stoch_k":        round(float(stk), 1) if stk is not None and not pd.isna(stk) else 50.0,
        "stoch_signal":   False,
        "volume_ratio":   round(vol_ratio, 2),
        "close":          close,
        "vwap":           round(float(vwap), 2) if vwap is not None and not pd.isna(vwap) else None,
        "atr":            round(float(atr), 2) if atr is not None and not pd.isna(atr) else None,
        "atr_multiplier": 1.5,
        "stop_loss":      stop_loss,
        "target":         target,
        "orb_high":       orb["high"],
        "orb_low":        orb["low"],
        "orb_width":      orb["width"],
        "orb_width_pct":  round(range_width_pct, 2),
        "orb_candles":    orb["candles"],
    }


def _scan_orb_one(symbol: str) -> tuple[Optional[dict], str]:
    """Fetch candles, patch LTP, compute indicators, score ORB setup."""
    try:
        df = md.fetch_candles(symbol)
        if df is None:
            return None, "fetch_failed"

        # Patch last candle close with real-time Kite LTP (same as mean reversion scanner)
        rt_ltp = md.get_rt_ltp(symbol)
        if rt_ltp > 0 and not df.empty:
            df = df.copy()
            df.iloc[-1, df.columns.get_loc("Close")] = rt_ltp

        df = md.compute_indicators(df)
        result = _score_orb_candidate(symbol, df)
        if isinstance(result, dict):
            return result, ""
        return None, result or "unknown"
    except Exception as exc:
        logger.warning("ORB scan error for %s: %s", symbol, exc)
        return None, "error"


def scan_orb_universe(
    symbols: list[str] = config.STOCK_UNIVERSE,
    top_n: int = 5,
    workers: int = 20,
) -> list[dict]:
    """
    Scan the stock universe in parallel for ORB breakout candidates.
    Returns top_n candidates sorted by score descending.
    """
    candidates = []
    rejections: dict[str, int] = {}

    try:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="orb") as pool:
            futures = {pool.submit(_scan_orb_one, sym): sym for sym in symbols}
            for future in as_completed(futures):
                candidate, reason = future.result()
                if candidate:
                    candidates.append(candidate)
                elif reason:
                    bucket = reason.split("(")[0]   # normalise parameterised reasons
                    rejections[bucket] = rejections.get(bucket, 0) + 1
    except RuntimeError:
        pass   # interpreter shutting down

    candidates.sort(key=lambda x: x["score"], reverse=True)
    top = candidates[:top_n]

    rejection_summary = "  |  ".join(
        f"{k}={v}" for k, v in sorted(rejections.items(), key=lambda x: -x[1])
    )
    logger.info(
        "ORB scan — %d/%d candidates | top %d%s",
        len(candidates), len(symbols), len(top),
        f"  |  rejections: {rejection_summary}" if rejection_summary else "",
    )
    return top
