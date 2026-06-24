"""
backtest_orb.py — Validate the Opening Range Breakout (ORB) strategy on Indian
intraday data BEFORE building it (Zarattini/Aziz showed ORB works in US equities;
this checks whether it survives Indian costs).

Rules (matches strategy_orb.py + the research's "stocks in play" idea):
  - Opening range = first 15 min (9:15-9:29). Skip if range < MIN_OR_WIDTH (not
    "in play"). Stop = opposite side of the range; R = entry-to-stop distance.
  - Entry = first post-range bar that CLOSES beyond the range, on volume ≥ 1.5×
    its 20-bar average. LONG above the high, SHORT below the low (both directions).
  - No new entries after noon. Exit at target (sweep), stop, or 3pm squareoff.
  - Net of intraday charges, stress-tested at 3 cost levels.

Run:  venv/bin/python backtest_orb.py
"""

import sys
from datetime import time as dtime
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

import config
import backtest_intraday as bti   # reuse _yf_ticker

IST = ZoneInfo("Asia/Kolkata")

OR_END        = dtime(9, 30)    # 15-min opening range
ENTRY_CUTOFF  = dtime(12, 0)    # no new entries after noon
SQUAREOFF     = dtime(15, 0)
MIN_OR_WIDTH  = 0.003           # range ≥ 0.3% of price ("in play")
VOL_MULT      = 1.5             # breakout bar volume ≥ 1.5× its 20-bar avg
TARGETS_R     = [1.0, 1.5, 2.0, 3.0]
CHARGE_LEVELS = {"light 0.08%": 0.0008, "likely 0.12%": 0.0012, "harsh 0.20%": 0.0020}


def orb_test_symbol(sym: str) -> list[dict]:
    try:
        raw = yf.download(bti._yf_ticker(sym), period="60d", interval="5m",
                          progress=False, auto_adjust=True)
    except Exception:
        return []
    if raw is None or len(raw) < 50:
        return []
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [c[0] for c in raw.columns]

    idx = pd.to_datetime(raw.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    raw.index = idx.tz_convert(IST)
    raw = raw[["Open", "High", "Low", "Close", "Volume"]].dropna()
    raw["vol_ma"] = raw["Volume"].rolling(20).mean()
    raw["date"] = raw.index.normalize()
    raw["t"] = raw.index.time

    trades = []
    for _, day in raw.groupby("date"):
        day = day.sort_index()
        or_bars = day[day["t"] < OR_END]
        if len(or_bars) < 2:
            continue
        or_high = float(or_bars["High"].max())
        or_low  = float(or_bars["Low"].min())
        if or_low <= 0 or (or_high - or_low) / or_low < MIN_OR_WIDTH:
            continue

        post = day[(day["t"] >= OR_END) & (day["t"] < ENTRY_CUTOFF)]
        or_width_pct = (or_high - or_low) / or_low
        entry = stop = None
        direction = None
        entry_ts = None
        breakout_vr = 0.0
        for ts, b in post.iterrows():
            vma = float(b["vol_ma"]) if not pd.isna(b["vol_ma"]) else 0
            vr = (float(b["Volume"]) / vma) if vma > 0 else 0
            if vr < VOL_MULT:
                continue
            c = float(b["Close"])
            if c > or_high:
                direction, entry, stop, entry_ts, breakout_vr = "long", c, or_low, ts, vr
                break
            if c < or_low:
                direction, entry, stop, entry_ts, breakout_vr = "short", c, or_high, ts, vr
                break
        if entry is None:
            continue
        R = abs(entry - stop)
        if R <= 0:
            continue

        fwd = day[(day.index > entry_ts) & (day["t"] <= SQUAREOFF)]
        if fwd.empty:
            continue
        out = {rr: None for rr in TARGETS_R}
        for _, b in fwd.iterrows():
            h, l = float(b["High"]), float(b["Low"])
            if direction == "long":
                stopped = l <= stop
                for rr in TARGETS_R:
                    if out[rr] is None:
                        if stopped:                       # ties → stop
                            out[rr] = -1.0
                        elif h >= entry + rr * R:
                            out[rr] = rr
            else:  # short
                stopped = h >= stop
                for rr in TARGETS_R:
                    if out[rr] is None:
                        if stopped:
                            out[rr] = -1.0
                        elif l <= entry - rr * R:
                            out[rr] = rr
        exit_close = float(fwd.iloc[-1]["Close"])
        sq_r = ((exit_close - entry) if direction == "long" else (entry - exit_close)) / R
        for rr in TARGETS_R:
            if out[rr] is None:
                out[rr] = sq_r
        out["_charge_r_per_cost"] = {name: c * entry / R for name, c in CHARGE_LEVELS.items()}
        out["_orw"] = or_width_pct       # opening-range width (in-play proxy)
        out["_vr"] = breakout_vr         # breakout volume ratio (in-play proxy)
        trades.append(out)
    return trades


def main() -> None:
    syms = [s for s in config.STOCK_UNIVERSE if s not in config.MEAN_REVERSION_BLACKLIST]
    print(f"ORB backtest: {len(syms)} symbols, 60d 5m, 15-min range, long+short, "
          f"in-play filter (range≥{MIN_OR_WIDTH*100:.1f}%, vol≥{VOL_MULT}x)\n")

    rows = []
    for k, sym in enumerate(syms, 1):
        t = orb_test_symbol(sym)
        rows.extend(t)
        print(f"  [{k}/{len(syms)}] {sym}: {len(t)} ORB setups", file=sys.stderr)

    if not rows:
        print("No ORB setups — download failed or filters too strict.")
        return

    n = len(rows)
    print(f"\n{'='*64}")
    print(f"ORB (long+short) — {n} setups, 60 days. NET R at 3 cost levels:")
    print(f"{'='*64}")
    hdr = "  " + "target".rjust(6) + "  " + "win%".rjust(5)
    for name in CHARGE_LEVELS:
        hdr += "  " + name.rjust(15)
    print(hdr)
    for rr in TARGETS_R:
        gross = [r[rr] for r in rows]
        g = sum(gross) / n
        w = sum(1 for v in gross if v > 0) / n * 100
        line = f"  {rr:>5}R  {w:>4.0f}%"
        for name in CHARGE_LEVELS:
            ch = sum(r["_charge_r_per_cost"][name] for r in rows) / n
            net = g - ch
            tag = "✓" if net > 0.05 else ("~" if net > -0.05 else "✗")
            line += f"  {net:>+10.3f}R {tag}"
        print(line)
    # "STOCKS IN PLAY" test — does restricting to high-conviction setups help?
    # Use the +2R target (mid of the sweep) at the 'likely' cost level.
    RR = 2.0
    cost = "likely 0.12%"
    def net_of(sub):
        if not sub:
            return None, 0
        g = sum(r[RR] for r in sub) / len(sub)
        ch = sum(r["_charge_r_per_cost"][cost] for r in sub) / len(sub)
        return g - ch, len(sub)

    print(f"\n  'STOCKS IN PLAY' filter (target {RR}R, {cost} cost):")
    # by opening-range width (wider = more in play)
    for label, lo in [("range ≥0.5%", 0.005), ("range ≥0.8%", 0.008), ("range ≥1.2%", 0.012)]:
        net, cnt = net_of([r for r in rows if r["_orw"] >= lo])
        if net is not None:
            tag = "✓" if net > 0.05 else "~" if net > -0.05 else "✗"
            print(f"    {label:<14} {cnt:>5} setups   net {net:+.3f}R {tag}")
    # by breakout volume (higher = more in play)
    for label, lo in [("vol ≥2.5×", 2.5), ("vol ≥4×", 4.0), ("vol ≥6×", 6.0)]:
        net, cnt = net_of([r for r in rows if r["_vr"] >= lo])
        if net is not None:
            tag = "✓" if net > 0.05 else "~" if net > -0.05 else "✗"
            print(f"    {label:<14} {cnt:>5} setups   net {net:+.3f}R {tag}")
    # both: widest range AND highest volume
    net, cnt = net_of([r for r in rows if r["_orw"] >= 0.008 and r["_vr"] >= 4.0])
    if net is not None:
        tag = "✓" if net > 0.05 else "~" if net > -0.05 else "✗"
        print(f"    {'range≥0.8%+vol≥4×':<14} {cnt:>5} setups   net {net:+.3f}R {tag}")


if __name__ == "__main__":
    main()
