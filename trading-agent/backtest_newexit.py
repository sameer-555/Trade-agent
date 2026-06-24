"""
backtest_newexit.py — Test the 2026-06-17 exit redesign on historical setups.

Instead of waiting weeks for live paper trades, this runs the NEW exit
(full position out at config.TARGET_RR, hard -1R ATR stop) against months of
real 5-minute data and reports expectancy in R over thousands of setups.

Each setup's `newexit_r` is the R-multiple outcome under the new rules
(computed bar-by-bar in backtest_intraday.backtest_symbol). We summarise gross
expectancy and a charge-adjusted estimate.

Run:  venv/bin/python backtest_newexit.py
"""

import sys

import config
import backtest_intraday as bt

# A liquid, representative slice of the universe — enough symbols for a few
# thousand setups without downloading the entire list (keeps it fast).
SYMBOLS = [
    "RELIANCE", "TCS", "INFY", "ICICIBANK", "SBIN", "AXISBANK", "KOTAKBANK",
    "LT", "BHARTIARTL", "MARUTI", "TITAN", "SUNPHARMA", "TATASTEEL", "JSWSTEEL",
    "HINDALCO", "ONGC", "COALINDIA", "POWERGRID", "NTPC", "TATAPOWER",
    "ADANIPORTS", "BANKBARODA", "PNB", "CANBK", "MUTHOOTFIN", "CHOLAFIN",
    "ABB", "SIEMENS", "HAVELLS", "LUPIN", "AUROPHARMA", "BIOCON", "DLF",
    "PRESTIGE", "OBEROIRLTY", "BEL", "HAL", "APOLLOHOSP", "TATACOMM", "BANDHANBNK",
]

# Charge drag estimate (R units): round-trip Zerodha charges ≈ 0.10% of turnover;
# with the 0.4% min SL distance, R ≈ 0.4-0.6% of price, so charges ≈ ~0.2R.
CHARGE_R = 0.20


def main() -> None:
    print(f"Testing new exit: full out at +{config.TARGET_RR}R, -1R stop, "
          f"partial={config.ENABLE_PARTIAL_BOOKING}")
    print(f"Symbols: {len(SYMBOLS)} | downloading 60d of 5m data...\n")

    all_r = []
    per_symbol = {}
    _all_trades = []
    _per_symbol_r = {}
    for k, sym in enumerate(SYMBOLS, 1):
        try:
            trades = bt.backtest_symbol(sym)
        except Exception as exc:
            print(f"  [{k}/{len(SYMBOLS)}] {sym}: skipped ({exc})", file=sys.stderr)
            continue
        kept = [t for t in trades if t.get("newexit_r") is not None and "sweep_r" in t]
        rs = [t["newexit_r"] for t in kept]
        if rs:
            per_symbol[sym] = (len(rs), sum(rs) / len(rs))
            _per_symbol_r[sym] = rs
            all_r.extend(rs)
            _all_trades.extend(kept)
        print(f"  [{k}/{len(SYMBOLS)}] {sym}: {len(rs)} setups", file=sys.stderr)

    if not all_r:
        print("No setups produced — data download likely failed.")
        return

    n = len(all_r)
    print(f"\n{'='*60}")
    print(f"NEW EXIT BACKTEST — {n} setups across {len(per_symbol)} symbols")
    print(f"{'='*60}")

    # (1) Target sweep — is there a better full-exit target than +1.0R?
    print(f"\n  TARGET SWEEP (net = gross − {CHARGE_R}R charges):")
    print(f"    {'target':>7}  {'win%':>6}  {'gross R':>8}  {'net R':>7}  verdict")
    for rr in (1.0, 1.25, 1.5, 2.0, 2.5):
        vals = [t["sweep_r"][rr] for t in _all_trades]
        g = sum(vals) / len(vals)
        net = g - CHARGE_R
        w = sum(1 for v in vals if v > 0) / len(vals) * 100
        verdict = "PROFIT" if net > 0.05 else "~flat" if net > -0.05 else "LOSE"
        print(f"    {rr:>6}R  {w:>5.1f}%  {g:>+7.3f}  {net:>+6.3f}  {verdict}")

    # (2) Symbol selection — trade only symbols with a real positive edge?
    pos = {s: v for s, v in per_symbol.items() if v[1] - CHARGE_R > 0.05}
    sel_r = [r for s in pos for r in _per_symbol_r.get(s, [])]
    if sel_r:
        g = sum(sel_r) / len(sel_r)
        print(f"\n  IF WE TRADE ONLY THE {len(pos)} NET-POSITIVE SYMBOLS (at +1.0R):")
        print(f"    {len(sel_r)} setups | gross {g:+.3f}R | net {g-CHARGE_R:+.3f}R | "
              f"{'PROFITABLE' if g-CHARGE_R>0.05 else 'still thin'}")
        print(f"    symbols: {', '.join(sorted(pos))}")

    print(f"\n  Per-symbol (net, +1.0R), best & worst:")
    for s, (cnt, avg) in sorted(per_symbol.items(), key=lambda x: -x[1][1])[:6]:
        print(f"    {s:<12} {cnt:>4} setups  {avg-CHARGE_R:+.2f}R net")
    for s, (cnt, avg) in sorted(per_symbol.items(), key=lambda x: x[1][1])[:4]:
        print(f"    {s:<12} {cnt:>4} setups  {avg-CHARGE_R:+.2f}R net")


if __name__ == "__main__":
    main()
