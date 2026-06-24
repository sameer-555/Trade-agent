"""
backtest_swing.py — Validate a SWING mean-reversion strategy before building it.

The intraday version had no edge after costs (backtest_newexit.py). This tests
the same oversold signal held for DAYS instead of squared off intraday — where
the bounces are bigger (2-5%) and Zerodha delivery charges are tiny (₹0
brokerage), so the cost drag that killed intraday should mostly vanish.

Key honesty upgrades vs the intraday test:
  - 5 YEARS of daily data (the signal logic was tuned on ~1yr, so most of this
    is genuinely out-of-sample).
  - Bar-by-bar (daily) target/stop simulation, target sweep, delivery charges.

Run:  venv/bin/python backtest_swing.py
"""

import importlib.util
import sys

import pandas as pd
import yfinance as yf

import config

# `import backtest` would grab the backtest/ DIRECTORY, not backtest.py — load
# the file explicitly to reuse compute_signals / score_row / _yf_ticker.
_spec = importlib.util.spec_from_file_location("backtest_daily", "backtest.py")
bt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bt)

STOP_PCT    = 0.05          # 5% stop below entry (daily swings need room)
MAX_HOLD    = 10            # trading days, then exit at close
TARGETS_R   = [1.0, 1.5, 2.0, 2.5, 3.0]
CHARGE_PCT  = 0.0025        # ~0.25% round-trip delivery charges (STT 0.2% + DP/misc)
YEARS       = 5
MIN_SCORE   = 8

# charge drag in R units = round-trip cost / stop distance
CHARGE_R = CHARGE_PCT / STOP_PCT   # 0.0025 / 0.05 = 0.05R


def swing_test_symbol(sym: str) -> list[dict]:
    try:
        raw = yf.download(bt._yf_ticker(sym), period=f"{YEARS}y", interval="1d",
                          progress=False, auto_adjust=True)
    except Exception:
        return []
    if raw is None or len(raw) < 80:
        return []
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [c[0] for c in raw.columns]

    df = bt.compute_signals(raw).dropna(subset=["rsi", "stoch_k", "bb_lower", "vol_ratio"])
    if len(df) < 40:
        return []

    opens  = df["Open"].values
    highs  = df["High"].values
    lows   = df["Low"].values
    closes = df["Close"].values
    n = len(df)

    trades = []
    for i in range(n - 1):
        score, reason = bt.score_row(df.iloc[i], min_score=MIN_SCORE, symbol=sym)
        if reason != "pass":
            continue
        entry = float(opens[i + 1])
        if entry <= 0:
            continue
        stop = entry * (1 - STOP_PCT)
        R = entry - stop
        tgt = {rr: entry + rr * R for rr in TARGETS_R}
        out = {rr: None for rr in TARGETS_R}

        last = min(i + 1 + MAX_HOLD, n)
        for j in range(i + 1, last):
            h, l = float(highs[j]), float(lows[j])
            stopped = l <= stop
            for rr in TARGETS_R:
                if out[rr] is None:
                    if stopped:                 # ties → stop (conservative)
                        out[rr] = -1.0
                    elif h >= tgt[rr]:
                        out[rr] = rr
        exit_idx = min(i + MAX_HOLD, n - 1)
        for rr in TARGETS_R:
            if out[rr] is None:                 # neither hit — exit at close
                out[rr] = (float(closes[exit_idx]) - entry) / R
        trades.append(dict(out))                # GROSS R (charges applied in report)
    return trades


def main() -> None:
    syms = [s for s in config.STOCK_UNIVERSE if s not in config.MEAN_REVERSION_BLACKLIST]
    print(f"Swing MR backtest: {len(syms)} symbols, {YEARS}y daily, "
          f"{STOP_PCT*100:.0f}% stop, ≤{MAX_HOLD}d hold, net of ~{CHARGE_PCT*100:.2f}% charges\n")

    rows = []
    for k, sym in enumerate(syms, 1):
        t = swing_test_symbol(sym)
        rows.extend(t)
        print(f"  [{k}/{len(syms)}] {sym}: {len(t)} setups", file=sys.stderr)

    if not rows:
        print("No setups — download failed.")
        return

    n = len(rows)
    print(f"\n{'='*64}")
    print(f"SWING MR — {n} setups, {YEARS} years. NET R at 3 charge assumptions:")
    print(f"{'='*64}")
    # charge in R = round-trip cost / stop distance, for each cost assumption
    charge_levels = {"optimistic 0.25%": 0.0025, "likely 0.35%": 0.0035, "harsh 0.50%": 0.0050}
    hdr = "  " + "target".rjust(6) + "  " + "win%".rjust(5)
    for name in charge_levels:
        hdr += "  " + name.rjust(17)
    print(hdr)
    for rr in TARGETS_R:
        gross = [r[rr] for r in rows]
        g = sum(gross) / n
        w = sum(1 for v in gross if v > 0) / n * 100
        line = f"  {rr:>5}R  {w:>4.0f}%"
        for cpct in charge_levels.values():
            net = g - cpct / STOP_PCT
            tag = "✓" if net > 0.03 else ("~" if net > -0.03 else "✗")
            line += f"  {net:>+11.3f}R {tag:>4}"
        print(line)
    print(f"\n  ✓ = profitable after costs | R = {STOP_PCT*100:.0f}% per trade | ~{n//YEARS} trades/yr")
    print("  (Zerodha charges ₹0 brokerage on delivery; main cost is 0.2% STT round-trip.)")


if __name__ == "__main__":
    main()
