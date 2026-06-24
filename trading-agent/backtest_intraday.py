"""
backtest_intraday.py — Intraday (5-minute) validation of the mean-reversion strategy.

Why this matters over daily backtest:
  - Our bot is INTRADAY: enters on 5m signals, exits by 3pm same day.
  - Daily close-to-close returns are only a proxy; this measures actual intraday bounces.
  - Uses the same indicator logic as market_data.py on 5m bars.
  - Covers 58 trading days (yfinance 5m limit: 60 calendar days).

Entry model: signal fires on bar N → entry at open of bar N+1.
Exit options measured per trade:
  - ret_squareoff : return from entry to 3:00pm close (our actual strategy)
  - ret_30m       : return if exiting 30 minutes after entry
  - ret_60m       : return if exiting 60 minutes after entry
  - hit_target    : did price reach entry + 0.5% before 3pm?
  - hit_sl        : did price drop to entry - (ATR × 1.5) before 3pm?

Usage:
    python3 backtest_intraday.py [--symbols A,B,...] [--min-score 8] [--csv]
"""

import argparse
import csv
import sys
from datetime import time as dtime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

import config

IST = ZoneInfo("Asia/Kolkata")
SQUAREOFF_TIME = dtime(15, 0)   # 3:00pm IST — must exit by here
SIGNAL_CUTOFF  = dtime(14, 30)  # no new entries after 2:30pm (< 30min left)
WARMUP_BARS    = 3              # skip first 3 bars of each day (15min gap-settle; indicators pre-computed across days)

# ---------------------------------------------------------------------------
# Blacklist — kept in sync with config.py
# ---------------------------------------------------------------------------
BLACKLIST: set = {
    "BPCL", "POLYCAB", "ITC", "SBICARD", "ADANIENT", "COFORGE", "INDIGO",
}

# ---------------------------------------------------------------------------
# Ticker aliases — kept in sync with backtest.py
# ---------------------------------------------------------------------------
TICKER_ALIASES: dict[str, str] = {
    "TATAMOTORS": "TATAMTRDVR.NS",
    "ZOMATO":     "ETERNAL.NS",
    "M&M":        "M&M.NS",
    "MM":         "M&M.NS",
}


def _yf_ticker(symbol: str) -> str:
    return TICKER_ALIASES.get(symbol, f"{symbol}.NS")


# ---------------------------------------------------------------------------
# Indicator computation — mirrors market_data.py on 5m bars
# ---------------------------------------------------------------------------

def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain  = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss  = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _stoch_k(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    lo    = low.rolling(period).min()
    hi    = high.rolling(period).max()
    denom = (hi - lo).replace(0, np.nan)
    return 100 * (close - lo) / denom


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def compute_signals(df: pd.DataFrame) -> pd.DataFrame:
    df    = df.copy()
    close = df["Close"]
    df["rsi"]     = _rsi(close)
    df["stoch_k"] = _stoch_k(df["High"], df["Low"], close)
    df["vol_ma"]  = df["Volume"].rolling(20).mean()
    df["vol_ratio"] = df["Volume"] / df["vol_ma"].replace(0, np.nan)
    df["atr"]     = _atr(df["High"], df["Low"], close)

    bb_mid        = close.rolling(20).mean()
    bb_std        = close.rolling(20).std()
    df["bb_lower"] = bb_mid - 2.0 * bb_std

    ema_fast      = close.ewm(span=12, adjust=False).mean()
    ema_slow      = close.ewm(span=26, adjust=False).mean()
    macd          = ema_fast - ema_slow
    macd_sig      = macd.ewm(span=9, adjust=False).mean()
    df["macd_cross"] = (macd > macd_sig) & (macd.shift(1) <= macd_sig.shift(1))

    df["bb_signal"] = close <= df["bb_lower"] * 1.002
    return df


# ---------------------------------------------------------------------------
# Score a single 5m bar — same logic as market_data._score_candidate
# ---------------------------------------------------------------------------

def score_bar(row: pd.Series, prev: pd.Series) -> tuple[int | None, str]:
    rsi       = row["rsi"]
    stoch_k   = row["stoch_k"]
    vol_ratio = row["vol_ratio"]
    bb_signal = row["bb_signal"]
    macd_cross = row["macd_cross"]

    if any(pd.isna(v) for v in [rsi, stoch_k, vol_ratio]):
        return None, "missing_data"

    if rsi > 33:
        return None, f"rsi_ceiling({rsi:.1f})"

    if vol_ratio < 1.2:
        return None, f"low_volume({vol_ratio:.2f}x)"

    stoch_signal = stoch_k < 20

    if not bb_signal and not stoch_signal:
        return None, "no_primary_signal"

    score = 0.0
    if bb_signal:
        score += 3
    if stoch_signal:
        score += 3
    if rsi < 25:
        score += 5
    elif rsi < 30:
        score += 3
    else:
        score += 1
    if macd_cross:
        score += 2
    if vol_ratio >= 2.0:
        score += 2
    elif vol_ratio >= 1.5:
        score += 1

    return int(score), "pass"


# ---------------------------------------------------------------------------
# Per-symbol intraday backtest
# ---------------------------------------------------------------------------

def backtest_symbol(symbol: str, min_score: int = 8) -> list[dict]:
    if symbol in BLACKLIST:
        return []

    yf_sym = _yf_ticker(symbol)
    try:
        raw = yf.download(yf_sym, period="60d", interval="5m",
                          progress=False, auto_adjust=True)
    except Exception as exc:
        print(f"  {symbol}: download failed — {exc}", file=sys.stderr)
        return []

    if raw is None or len(raw) < 50:
        return []

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [c[0] for c in raw.columns]

    df = compute_signals(raw)

    # Group by date
    df["date"] = df.index.normalize()
    trades = []

    for date, day_df in df.groupby("date"):
        day_df = day_df.sort_index()
        bars   = day_df.reset_index()

        # Pre-build price arrays for fast forward-scan
        opens   = bars["Open"].values
        highs   = bars["High"].values
        lows    = bars["Low"].values
        closes  = bars["Close"].values
        times   = bars["Datetime"].dt.time.values if "Datetime" in bars.columns else \
                  bars.iloc[:, 0].dt.time.values

        n = len(bars)
        if n < WARMUP_BARS + 2:
            continue

        for i in range(WARMUP_BARS, n - 1):
            bar_time = times[i]

            # No new entries after cutoff
            if bar_time >= SIGNAL_CUTOFF:
                break

            row  = bars.iloc[i]
            prev = bars.iloc[i - 1]
            score, reason = score_bar(row, prev)
            if reason != "pass" or score < min_score:
                continue

            # Entry: next bar's open
            entry_price = float(opens[i + 1])
            if entry_price <= 0:
                continue

            atr_val = float(row["atr"]) if not pd.isna(row["atr"]) else 0
            sl_price = entry_price - 1.5 * atr_val if atr_val > 0 else entry_price * 0.985
            tgt_price = entry_price * 1.005  # 0.5% minimum target

            # Find squareoff bar (first bar at or past 3:00pm)
            sq_idx = None
            for j in range(i + 1, n):
                if times[j] >= SQUAREOFF_TIME:
                    sq_idx = j
                    break
            if sq_idx is None:
                sq_idx = n - 1  # use last bar

            exit_close = float(closes[sq_idx])
            ret_sq = (exit_close - entry_price) / entry_price * 100

            # Fixed hold periods
            def ret_at(bars_ahead: int) -> float | None:
                j = i + 1 + bars_ahead
                if j >= n:
                    return None
                return (float(closes[j]) - entry_price) / entry_price * 100

            # Scan forward to check target/SL hit, max gain/loss
            target_hit = sl_hit = False
            max_gain = max_loss = 0.0
            # NEW EXIT (2026-06-17 strategy): full position out at +1.0R target,
            # hard -1R ATR stop, R = entry - sl_price (= 1.5×ATR). Bar-by-bar so
            # we know which hit FIRST; ties within a bar resolve to the stop
            # (conservative). If neither hits by squareoff, exit 3pm close in R.
            R_price = entry_price - sl_price
            _SWEEP = (1.0, 1.25, 1.5, 2.0, 2.5)
            _tgt_px = {rr: entry_price + rr * R_price for rr in _SWEEP}
            sweep_r = {rr: None for rr in _SWEEP}
            for j in range(i + 1, sq_idx + 1):
                h, l = float(highs[j]), float(lows[j])
                max_gain = max(max_gain, (h - entry_price) / entry_price * 100)
                max_loss = min(max_loss, (l - entry_price) / entry_price * 100)
                if not target_hit and h >= tgt_price:
                    target_hit = True
                if not sl_hit and l <= sl_price:
                    sl_hit = True
                if R_price > 0:
                    stopped = l <= sl_price
                    for rr in _SWEEP:
                        if sweep_r[rr] is None:
                            if stopped:            # ties → stop (conservative)
                                sweep_r[rr] = -1.0
                            elif h >= _tgt_px[rr]:
                                sweep_r[rr] = rr
            for rr in _SWEEP:
                if sweep_r[rr] is None:
                    sweep_r[rr] = ((exit_close - entry_price) / R_price) if R_price > 0 else 0.0
            newexit_r = sweep_r[config.TARGET_RR]

            rsi   = float(row["rsi"])
            rsi_band = (
                "≤25"   if rsi <= 25 else
                "26–30" if rsi <= 30 else
                "31–33"
            )

            r30 = ret_at(6)   # 30 min = 6 bars
            r60 = ret_at(12)  # 60 min = 12 bars

            trades.append({
                "symbol":      symbol,
                "date":        str(date)[:10],
                "time":        str(bar_time)[:5],
                "entry":       round(entry_price, 2),
                "rsi":         round(rsi, 1),
                "rsi_band":    rsi_band,
                "stoch_k":     round(float(row["stoch_k"]), 1),
                "vol_ratio":   round(float(row["vol_ratio"]), 2),
                "score":       score,
                "bb_signal":   int(row["bb_signal"]),
                "macd_cross":  int(row["macd_cross"]),
                "ret_squareoff": round(ret_sq, 3),
                "ret_30m":     round(r30, 3) if r30 is not None else None,
                "ret_60m":     round(r60, 3) if r60 is not None else None,
                "hit_target":  int(target_hit),
                "hit_sl":      int(sl_hit),
                "max_gain":    round(max_gain, 3),
                "max_loss":    round(max_loss, 3),
                "newexit_r":   round(newexit_r, 3),
                "sweep_r":     {rr: round(v, 3) for rr, v in sweep_r.items()},
            })

    return trades


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

RSI_BAND_ORDER = ["≤25", "26–30", "31–33"]


def _band_row(subset: pd.Series, label: str) -> str:
    if subset.empty:
        return ""
    w = (subset > 0).sum()
    return (f"  {label:<10}  {len(subset):>5}  {w/len(subset)*100:>5.1f}%  "
            f"{subset.mean():>6.2f}%  {subset.median():>8.2f}%  "
            f"{subset.quantile(0.1):>5.2f}%  {subset.quantile(0.9):>5.2f}%")


def analyze(trades: list[dict]) -> None:
    if not trades:
        print("\nNo intraday setups found.")
        return

    df    = pd.DataFrame(trades)
    total = len(df)

    print(f"\n{'='*60}")
    print(f"Intraday setups: {total}  |  Symbols: {df['symbol'].nunique()}")
    print(f"Date range: {df['date'].min()} → {df['date'].max()}")
    print(f"Target hit: {df['hit_target'].mean()*100:.1f}%  |  "
          f"SL hit: {df['hit_sl'].mean()*100:.1f}%")

    hdr = f"  {'RSI band':<10}  {'n':>5}  {'win%':>6}  {'avg%':>7}  {'median%':>9}  {'p10%':>6}  {'p90%':>6}"
    sep = f"  {'-'*10}  {'-'*5}  {'-'*6}  {'-'*7}  {'-'*9}  {'-'*6}  {'-'*6}"

    for col, label in [("ret_squareoff", "3pm squareoff"), ("ret_30m", "30-min hold"), ("ret_60m", "60-min hold")]:
        valid = df[col].dropna()
        if valid.empty:
            continue
        wins = (valid > 0).sum()
        print(f"\n--- {label} ---")
        print(f"  Overall: win={wins/len(valid)*100:.1f}%  avg={valid.mean():.3f}%  "
              f"median={valid.median():.3f}%  p10={valid.quantile(0.1):.3f}%  p90={valid.quantile(0.9):.3f}%")
        print(hdr)
        print(sep)
        for band in RSI_BAND_ORDER:
            row = _band_row(df[df["rsi_band"] == band][col].dropna(), band)
            if row:
                print(row)

    # Time-of-day breakdown (squareoff return)
    print(f"\n--- Time of day (squareoff return) ---")
    df["hour"] = df["time"].str[:2].astype(int)
    df["session"] = pd.cut(df["hour"], bins=[9,11,13,15],
                           labels=["morning 9–11", "midday 11–1", "afternoon 1–3"],
                           right=False)
    print(hdr)
    print(sep)
    for sess in ["morning 9–11", "midday 11–1", "afternoon 1–3"]:
        row = _band_row(df[df["session"] == sess]["ret_squareoff"].dropna(), str(sess))
        if row:
            print(row)

    # Score distribution
    print(f"\n--- Score distribution (squareoff return) ---")
    score_dist = (
        df.groupby("score")["ret_squareoff"]
        .agg(count="count",
             win_rate=lambda x: (x.dropna() > 0).mean() * 100,
             avg_ret="mean")
        .sort_index()
    )
    print(score_dist.to_string())

    # Per-symbol (min 3 setups, sorted by win rate)
    print(f"\n--- Per-symbol: squareoff win rate (min 3 setups) ---")
    sym = (
        df.groupby("symbol")["ret_squareoff"]
        .agg(n="count",
             win_rate=lambda x: (x.dropna() > 0).mean() * 100,
             avg_ret="mean",
             avg_rsi=lambda x: df.loc[x.index, "rsi"].mean())
        .query("n >= 3")
        .sort_values("win_rate", ascending=False)
    )
    print(f"  {'Symbol':<15} {'n':>4}  {'win%':>6}  {'avg%':>7}  {'avg_rsi':>8}")
    print(f"  {'-'*15}  {'-'*4}  {'-'*6}  {'-'*7}  {'-'*8}")
    for s, row in sym.iterrows():
        print(f"  {s:<15} {int(row['n']):>4}  {row['win_rate']:>5.1f}%  "
              f"{row['avg_ret']:>6.3f}%  {row['avg_rsi']:>7.1f}")


def save_csv(trades: list[dict], path: str = "backtest_intraday_results.csv") -> None:
    if not trades:
        return
    keys = list(trades[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(trades)
    print(f"\nResults saved → {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

DEFAULT_SYMBOLS = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
    "HINDUNILVR", "SBIN", "BHARTIARTL", "KOTAKBANK", "LT",
    "AXISBANK", "ASIANPAINT", "MARUTI", "TITAN", "SUNPHARMA",
    "WIPRO", "ULTRACEMCO", "NESTLEIND", "POWERGRID", "NTPC",
    "TECHM", "HCLTECH", "BAJFINANCE", "BAJAJFINSV", "TATAPOWER",
    "TATASTEEL", "JSWSTEEL", "HINDALCO", "ONGC", "COALINDIA",
    "BPCL", "GRASIM", "DIVISLAB", "DRREDDY", "CIPLA",
    "EICHERMOT", "BRITANNIA", "TATACONSUM", "ADANIENT", "ADANIPORTS",
    "INDUSINDBK", "TRENT", "ITC", "SHRIRAMFIN", "IRCTC",
    "HAL", "BEL", "DLF", "APOLLOHOSP", "TVSMOTOR",
    "NAUKRI", "PERSISTENT", "COFORGE", "GAIL", "BANKBARODA",
    "CANBK", "PNB", "UNIONBANK", "FEDERALBNK", "IDFCFIRSTB",
    "BANDHANBNK", "CHOLAFIN", "MUTHOOTFIN", "PFC", "RECLTD",
    "SBICARD", "HDFCAMC", "HDFCLIFE", "ICICIPRULI", "SBILIFE",
    "ICICIGI", "LICI", "MPHASIS", "OFSS", "TATATECH",
    "ABB", "BHEL", "CGPOWER", "HAVELLS", "POLYCAB",
    "SIEMENS", "LUPIN", "AUROPHARMA", "TORNTPHARM", "ZYDUSLIFE",
    "IOC", "NMDC", "SAIL", "VEDL", "GODREJCP",
    "MARICO", "AMBUJACEM", "SHREECEM", "BOSCHLTD", "MOTHERSON",
    "OBEROIRLTY", "PRESTIGE", "INDUSTOWER", "INDIGO", "DIXON",
    "VOLTAS", "BAJAJ-AUTO", "M&M", "ZOMATO",
]


def main():
    parser = argparse.ArgumentParser(description="Intraday mean-reversion backtest (5m bars)")
    parser.add_argument("--symbols",   help="Comma-separated NSE symbols")
    parser.add_argument("--min-score", type=int, default=8)
    parser.add_argument("--csv",       action="store_true")
    args = parser.parse_args()

    symbols = [s.strip().upper() for s in args.symbols.split(",")] \
              if args.symbols else DEFAULT_SYMBOLS

    print(f"Intraday backtest: {len(symbols)} symbols | min_score={args.min_score} | "
          f"60d 5m data | entry=next-bar-open | exit=3pm")

    all_trades: list[dict] = []
    for i, sym in enumerate(symbols, 1):
        print(f"  [{i}/{len(symbols)}] {sym}...", end=" ", flush=True)
        trades = backtest_symbol(sym, min_score=args.min_score)
        print(f"{len(trades)} setups")
        all_trades.extend(trades)

    analyze(all_trades)

    if args.csv:
        save_csv(all_trades)


if __name__ == "__main__":
    main()
