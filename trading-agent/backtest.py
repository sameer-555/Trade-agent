"""
backtest.py — Historical validation of the mean-reversion strategy signals.

Usage:
    python3 backtest.py [--symbols RELIANCE,INFY,...] [--days 365] [--min-score 8]

Downloads daily OHLCV data from yfinance, computes BB/RSI/StochK/Volume signals,
identifies entry setups matching our scanner criteria, then measures forward returns
at +1d, +3d, +5d. Groups by RSI band to show whether RSI threshold matters.

Output:
    - Per-RSI-band win rate and avg return
    - Signal combination frequency table
    - Trade-level CSV (backtest_results.csv)
"""

import argparse
import csv
import sys
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

# ---------------------------------------------------------------------------
# Signal computation — mirrors market_data.py logic exactly
# ---------------------------------------------------------------------------

def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _stoch_k(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    lo = low.rolling(period).min()
    hi = high.rolling(period).max()
    denom = (hi - lo).replace(0, np.nan)
    return 100 * (close - lo) / denom


def _bollinger(close: pd.Series, period: int = 20, std_dev: float = 2.0) -> pd.DataFrame:
    mid = close.rolling(period).mean()
    std = close.rolling(period).std()
    return pd.DataFrame({
        "bb_upper": mid + std_dev * std,
        "bb_mid":   mid,
        "bb_lower": mid - std_dev * std,
    })


def _macd(close: pd.Series, fast: int = 12, slow: int = 26, sig: int = 9) -> pd.DataFrame:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=sig, adjust=False).mean()
    return pd.DataFrame({"macd": macd_line, "macd_signal": signal_line})


def _ema(close: pd.Series, span: int) -> pd.Series:
    return close.ewm(span=span, adjust=False).mean()


def compute_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Add all indicator columns to a daily OHLCV dataframe."""
    df = df.copy()
    df["rsi"]     = _rsi(df["Close"])
    df["stoch_k"] = _stoch_k(df["High"], df["Low"], df["Close"])
    bb = _bollinger(df["Close"])
    df["bb_lower"] = bb["bb_lower"]
    df["bb_mid"]   = bb["bb_mid"]
    macd_df = _macd(df["Close"])
    df["macd"]        = macd_df["macd"]
    df["macd_signal"] = macd_df["macd_signal"]
    df["ema20"] = _ema(df["Close"], 20)
    df["ema50"] = _ema(df["Close"], 50)
    avg_vol = df["Volume"].rolling(20).mean()
    df["vol_ratio"] = df["Volume"] / avg_vol.replace(0, np.nan)

    # Signals
    df["bb_signal"]   = df["Close"] <= df["bb_lower"]
    df["macd_cross"]  = (df["macd"] > df["macd_signal"]) & (df["macd"].shift(1) <= df["macd_signal"].shift(1))
    df["ema_bearish"] = df["ema20"] < df["ema50"]

    return df


BACKTEST_BLACKLIST: set = {
    "BPCL", "POLYCAB", "ITC", "SBICARD", "ADANIENT", "COFORGE", "INDIGO",
}


def score_row(row: pd.Series, min_score: int = 8, symbol: str = "") -> tuple[Optional[int], str]:
    """
    Returns (score, rejection_reason).  score is None if rejected before scoring.
    Mirrors _score_candidate in market_data.py — keep in sync.
    """
    if symbol in BACKTEST_BLACKLIST:
        return None, "blacklisted"

    rsi = row["rsi"]
    stoch_k = row["stoch_k"]
    bb_signal = row["bb_signal"]
    vol_ratio = row["vol_ratio"]
    macd_cross = row["macd_cross"]
    close = row["Close"]
    bb_lower = row["bb_lower"]

    if pd.isna(rsi) or pd.isna(stoch_k) or pd.isna(bb_lower) or pd.isna(vol_ratio):
        return None, "missing_data"

    # Hard RSI ceiling (lowered from 37 to 33 — backtest showed 34-37 is net-negative after brokerage)
    if rsi > 33:
        return None, f"rsi_ceiling({rsi:.1f})"

    # Volume floor
    if vol_ratio < 1.2:
        return None, f"low_volume({vol_ratio:.2f}x)"

    stoch_signal = stoch_k < 20

    # Must have at least one primary signal
    if not bb_signal and not stoch_signal:
        return None, "no_primary_signal"

    # Scoring — RSI tiers from empirical backtest data:
    #   RSI < 25  → 65.8% +3d win rate (+0.91% avg): 5 pts
    #   RSI 25-30 → 51.9% +3d win rate (+0.20% avg): 3 pts
    #   RSI 31-33 → 52.6% +3d win rate (+0.39% avg): 1 pt (marginal, needs confirmation)
    score = 0.0
    if bb_signal:
        score += 3
    if stoch_signal:
        score += 3
    if rsi < 25:
        score += 5
    elif rsi < 30:
        score += 3
    else:  # 30 <= rsi <= 33
        score += 1
    if macd_cross:
        score += 2
    if vol_ratio >= 2.0:
        score += 2
    elif vol_ratio >= 1.5:
        score += 1

    if score < min_score:
        return None, f"low_score({score:.1f}<{min_score})"

    return int(score), "pass"


# ---------------------------------------------------------------------------
# Forward-return measurement
# ---------------------------------------------------------------------------

def forward_returns(df: pd.DataFrame, idx: int, hold_days: list[int]) -> dict[int, float]:
    """Return close-to-close % return for each hold period from index idx."""
    entry_close = df["Close"].iloc[idx]
    result = {}
    for d in hold_days:
        future_idx = idx + d
        if future_idx < len(df):
            result[d] = (df["Close"].iloc[future_idx] - entry_close) / entry_close * 100
        else:
            result[d] = float("nan")
    return result


# ---------------------------------------------------------------------------
# Ticker alias map — NSE symbol → Yahoo Finance ticker
# Only needed for symbols where <symbol>.NS doesn't work
# ---------------------------------------------------------------------------
TICKER_ALIASES: dict[str, str] = {
    # TATAMOTORS DVR was merged into TATAMOTORS; Yahoo currently uses the DVR ticker
    "TATAMOTORS": "TATAMTRDVR.NS",
    # Zomato rebranded to Eternal Ltd; Yahoo hasn't updated the NSE ticker
    "ZOMATO": "ETERNAL.NS",
    # M&M: ampersand is valid in yfinance but breaks shell args — alias for safety
    "M&M": "M&M.NS",
    "MM": "M&M.NS",
}


def _yf_ticker(symbol: str) -> str:
    """Return the Yahoo Finance ticker string for an NSE symbol."""
    if symbol in TICKER_ALIASES:
        return TICKER_ALIASES[symbol]
    return f"{symbol}.NS"


# ---------------------------------------------------------------------------
# Per-symbol backtest
# ---------------------------------------------------------------------------

def backtest_symbol(
    ticker: str,
    days: int = 365,
    min_score: int = 8,
    hold_days: list[int] = [1, 3, 5],
) -> list[dict]:
    """Download daily data, compute signals, identify setups, record forward returns."""
    end = datetime.today()
    start = end - timedelta(days=days + 60)  # extra for warmup

    yf_sym = _yf_ticker(ticker)
    try:
        raw = yf.download(yf_sym, start=start.strftime("%Y-%m-%d"),
                          end=end.strftime("%Y-%m-%d"), progress=False, auto_adjust=True)
    except Exception as exc:
        print(f"  {ticker}: download failed — {exc}", file=sys.stderr)
        return []

    if raw is None or len(raw) < 50:
        return []

    # yfinance can return MultiIndex columns; flatten
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [c[0] for c in raw.columns]

    df = compute_signals(raw).dropna(subset=["rsi", "stoch_k", "bb_lower", "vol_ratio"])

    # Only analyse rows within the requested lookback window
    cutoff = end - timedelta(days=days)
    df = df[df.index >= cutoff.strftime("%Y-%m-%d")]

    trades = []
    for i, (date, row) in enumerate(df.iterrows()):
        score, reason = score_row(row, min_score=min_score, symbol=ticker)
        if reason != "pass":
            continue

        fwd = forward_returns(df, i, hold_days)
        rsi = row["rsi"]
        rsi_band = (
            "≤25"   if rsi <= 25 else
            "26–30" if rsi <= 30 else
            "31–33" if rsi <= 33 else
            "34–35" if rsi <= 35 else
            "36–37"
        )

        trades.append({
            "symbol":     ticker,
            "date":       str(date)[:10],
            "close":      round(float(row["Close"]), 2),
            "rsi":        round(rsi, 1),
            "rsi_band":   rsi_band,
            "stoch_k":    round(float(row["stoch_k"]), 1),
            "vol_ratio":  round(float(row["vol_ratio"]), 2),
            "bb_signal":  int(row["bb_signal"]),
            "macd_cross": int(row["macd_cross"]),
            "score":      score,
            **{f"ret_{d}d": round(fwd[d], 3) if not pd.isna(fwd.get(d, float("nan"))) else None
               for d in hold_days},
        })

    return trades


# ---------------------------------------------------------------------------
# Analysis / reporting
# ---------------------------------------------------------------------------

RSI_BAND_ORDER = ["≤25", "26–30", "31–33", "34–35", "36–37"]


def analyze(trades: list[dict], hold_days: list[int]) -> None:
    if not trades:
        print("\nNo setups found.")
        return

    df = pd.DataFrame(trades)
    total = len(df)
    print(f"\n{'='*60}")
    print(f"Total setups: {total}  |  Symbols: {df['symbol'].nunique()}")
    print(f"Date range: {df['date'].min()} → {df['date'].max()}")

    for d in hold_days:
        col = f"ret_{d}d"
        if col not in df.columns:
            continue
        valid = df[col].dropna()
        if valid.empty:
            continue
        wins = (valid > 0).sum()
        print(f"\n--- Forward return at +{d}d ---")
        print(f"  Overall: win_rate={wins/len(valid)*100:.1f}%  avg={valid.mean():.2f}%  "
              f"median={valid.median():.2f}%  p10={valid.quantile(0.1):.2f}%  p90={valid.quantile(0.9):.2f}%")

        # By RSI band
        print(f"  {'RSI band':<10}  {'n':>5}  {'win%':>6}  {'avg%':>7}  {'median%':>9}  {'p10%':>6}  {'p90%':>6}")
        print(f"  {'-'*10}  {'-'*5}  {'-'*6}  {'-'*7}  {'-'*9}  {'-'*6}  {'-'*6}")
        for band in RSI_BAND_ORDER:
            subset = df[df["rsi_band"] == band][col].dropna()
            if subset.empty:
                continue
            w = (subset > 0).sum()
            print(f"  {band:<10}  {len(subset):>5}  {w/len(subset)*100:>5.1f}%  "
                  f"{subset.mean():>6.2f}%  {subset.median():>8.2f}%  "
                  f"{subset.quantile(0.1):>5.2f}%  {subset.quantile(0.9):>5.2f}%")

    # Signal combination table
    print(f"\n--- Signal combinations (top 10 by count) ---")
    df["signals"] = (
        df["bb_signal"].map({1: "BB", 0: ""}) + " " +
        df["macd_cross"].map({1: "MACD", 0: ""})
    ).str.strip()
    combo_col = f"ret_{hold_days[0]}d"
    combo = (
        df.groupby("signals")[combo_col]
        .agg(count="count", win_rate=lambda x: (x.dropna() > 0).mean() * 100,
             avg_ret="mean")
        .sort_values("count", ascending=False)
        .head(10)
    )
    print(combo.to_string())

    # Score distribution
    print(f"\n--- Score distribution ---")
    score_dist = df.groupby("score")[f"ret_{hold_days[0]}d"].agg(
        count="count",
        win_rate=lambda x: (x.dropna() > 0).mean() * 100,
        avg_ret="mean",
    ).sort_index()
    print(score_dist.to_string())

    # Per-symbol breakdown sorted by +3d win rate (min 3 setups)
    primary_col = f"ret_{hold_days[1] if len(hold_days) > 1 else hold_days[0]}d"
    if primary_col in df.columns:
        print(f"\n--- Per-symbol: +{hold_days[1] if len(hold_days) > 1 else hold_days[0]}d win rate (min 3 setups) ---")
        sym_stats = (
            df.groupby("symbol")[primary_col]
            .agg(
                n="count",
                win_rate=lambda x: (x.dropna() > 0).mean() * 100,
                avg_ret="mean",
                avg_rsi=lambda x: df.loc[x.index, "rsi"].mean(),
            )
            .query("n >= 3")
            .sort_values("win_rate", ascending=False)
        )
        print(f"  {'Symbol':<15} {'n':>4}  {'win%':>6}  {'avg%':>7}  {'avg_rsi':>8}")
        print(f"  {'-'*15}  {'-'*4}  {'-'*6}  {'-'*7}  {'-'*8}")
        for sym, row in sym_stats.iterrows():
            print(f"  {sym:<15} {int(row['n']):>4}  {row['win_rate']:>5.1f}%  "
                  f"{row['avg_ret']:>6.2f}%  {row['avg_rsi']:>7.1f}")


def save_csv(trades: list[dict], path: str = "backtest_results.csv") -> None:
    if not trades:
        return
    keys = list(trades[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(trades)
    print(f"\nTrade-level results saved → {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

DEFAULT_SYMBOLS = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
    "HINDUNILVR", "SBIN", "BHARTIARTL", "KOTAKBANK", "LT",
    "AXISBANK", "ASIANPAINT", "MARUTI", "TITAN", "SUNPHARMA",
    "WIPRO", "HCLTECH", "BAJFINANCE", "TATASTEEL", "JSWSTEEL",
    "HINDALCO", "ONGC", "DRREDDY", "CIPLA", "M&M",
    "ITC", "NTPC", "POWERGRID", "ADANIPORTS", "INDUSINDBK",
]


def main():
    parser = argparse.ArgumentParser(description="Mean-reversion backtest")
    parser.add_argument("--symbols", help="Comma-separated NSE symbols (no .NS suffix)")
    parser.add_argument("--days",    type=int, default=365, help="Lookback in calendar days (default 365)")
    parser.add_argument("--min-score", type=int, default=8, help="Min score gate (default 8)")
    parser.add_argument("--hold",   help="Hold periods in days, comma-sep (default 1,3,5)")
    parser.add_argument("--csv",    action="store_true", help="Save per-trade CSV")
    args = parser.parse_args()

    symbols = args.symbols.split(",") if args.symbols else DEFAULT_SYMBOLS
    symbols = [s.strip().upper() for s in symbols]
    hold_days = [int(x) for x in args.hold.split(",")] if args.hold else [1, 3, 5]

    print(f"Backtesting {len(symbols)} symbols | {args.days} days | min_score={args.min_score} | hold={hold_days}d")

    all_trades: list[dict] = []
    for i, sym in enumerate(symbols, 1):
        print(f"  [{i}/{len(symbols)}] {sym}...", end=" ", flush=True)
        trades = backtest_symbol(sym, days=args.days, min_score=args.min_score, hold_days=hold_days)
        print(f"{len(trades)} setups")
        all_trades.extend(trades)

    analyze(all_trades, hold_days)

    if args.csv:
        save_csv(all_trades)


if __name__ == "__main__":
    main()
