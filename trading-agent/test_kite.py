"""
test_kite.py — Pre-flight Kite API diagnostic.

Runs through every API call the trading bot makes (reads only, zero orders)
and reports pass / fail for each. Run this once after bot starts to confirm
Kite MCP is healthy before the dry run.

Usage:
    python test_kite.py
"""

import json
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

load_dotenv()

from kite_client import KiteClient, KiteConnectionError
import config

IST = ZoneInfo("Asia/Kolkata")

PASS = "  PASS"
FAIL = "  FAIL"
WARN = "  WARN"

results: list[tuple[str, str, str]] = []   # (test_name, status, detail)


def check(name: str, fn, warn_only: bool = False):
    """Run fn(), record pass/fail, print result immediately."""
    try:
        result = fn()
        detail = str(result)[:120] if result is not None else "(empty)"
        results.append((name, PASS, detail))
        print(f"{PASS}  {name}")
        print(f"         {detail}")
        return result
    except Exception as exc:
        status = WARN if warn_only else FAIL
        results.append((name, status, str(exc)))
        print(f"{status}  {name}")
        print(f"         {exc}")
        return None


def separator(title: str = ""):
    line = "─" * 60
    if title:
        print(f"\n{line}")
        print(f"  {title}")
        print(line)
    else:
        print(line)


def main():
    print("\n" + "=" * 60)
    print("  Kite API Diagnostic")
    print(f"  {datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')}")
    print("=" * 60)

    kite = KiteClient()

    # ------------------------------------------------------------------
    # 1. Authentication
    # ------------------------------------------------------------------
    separator("1. Authentication")

    authed = check("is_authenticated()", kite.is_authenticated)
    if not authed:
        print("\n  Bot is not authenticated. Starting OAuth flow...\n")
        success = kite.login_and_wait(timeout_seconds=300)
        if not success:
            print(f"\n{FAIL}  Kite login timed out — cannot continue diagnostic.")
            sys.exit(1)
        authed = check("is_authenticated() after login", kite.is_authenticated)
        if not authed:
            print(f"\n{FAIL}  Still not authenticated after login — check MCP server.")
            sys.exit(1)

    # ------------------------------------------------------------------
    # 2. Account & Portfolio
    # ------------------------------------------------------------------
    separator("2. Account & Portfolio")

    margins = check("get_margins()", kite.get_margins)
    if margins:
        equity = margins.get("equity", {})
        net = equity.get("net", "N/A")
        available = equity.get("available", {}).get("live_balance", "N/A")
        print(f"         → Net: ₹{net}  |  Live balance: ₹{available}")

    portfolio = check("get_portfolio() / get_positions()", kite.get_portfolio)
    if portfolio is not None:
        net_pos = portfolio.get("net", [])
        open_pos = [p for p in net_pos if p.get("quantity", 0) != 0]
        print(f"         → {len(net_pos)} total positions, {len(open_pos)} open")
        for p in open_pos:
            print(f"           {p.get('tradingsymbol')} qty={p.get('quantity')} "
                  f"avg=₹{p.get('average_price')} pnl=₹{p.get('pnl', 0):.2f}")

    orders = check("get_orders()", kite.get_orders)
    if orders is not None:
        active = [o for o in orders if o.get("status") not in ("CANCELLED", "REJECTED", "COMPLETE")]
        print(f"         → {len(orders)} total orders, {len(active)} active")

    # ------------------------------------------------------------------
    # 3. Instrument token cache
    # ------------------------------------------------------------------
    separator("3. Instrument Token Cache")

    check("load_instruments('NSE')", lambda: kite.load_instruments("NSE"))

    test_symbols = ["RELIANCE", "HDFCBANK", "TCS", "INFY", "SBIN"]
    missing = [s for s in test_symbols if s not in kite._instrument_token_cache]
    if missing:
        results.append(("instrument_token_cache", WARN, f"Missing tokens: {missing}"))
        print(f"{WARN}  Instrument token cache — missing: {missing}")
        print(f"         Historical data for these will fall back to yfinance")
    else:
        results.append(("instrument_token_cache", PASS, "All test symbols cached"))
        print(f"{PASS}  Instrument token cache — all test symbols present")
        for s in test_symbols:
            print(f"         {s} → token {kite._instrument_token_cache[s]}")

    # ------------------------------------------------------------------
    # 4. Real-time quotes
    # ------------------------------------------------------------------
    separator("4. Real-time Quotes (get_quote)")

    for symbol in ["RELIANCE", "HDFCBANK", "^NSEI"]:
        exchange = "NSE" if not symbol.startswith("^") else "NSE"
        key = f"NSE:{symbol}"

        def _quote(sym=symbol, exch=exchange):
            return kite.get_quote(sym, exch)

        result = check(f"get_quote({symbol})", _quote)
        if result:
            data = result.get(key, result.get(symbol, {}))
            ltp = data.get("last_price", "N/A")
            print(f"         → LTP: ₹{ltp}")

    # ------------------------------------------------------------------
    # 5. Historical data (Kite + yfinance fallback)
    # ------------------------------------------------------------------
    separator("5. Historical / Candle Data")

    import market_data as md
    md.set_kite_client(kite)

    for symbol, interval, days in [
        ("RELIANCE", config.CANDLE_INTERVAL, config.LOOKBACK_DAYS),
        ("HDFCBANK", config.CANDLE_INTERVAL, config.LOOKBACK_DAYS),
        ("^NSEI",    config.CANDLE_INTERVAL, 5),
    ]:
        def _candles(sym=symbol, ivl=interval, d=days):
            df = md.fetch_candles(sym, interval=ivl, days=d)
            if df is None:
                raise RuntimeError("fetch_candles returned None")
            return f"{len(df)} rows | last close ₹{df['Close'].iloc[-1]:.2f}"

        check(f"fetch_candles({symbol}, {interval}, {days}d)", _candles)

    # ------------------------------------------------------------------
    # 6. Indicators + Scanner (one symbol)
    # ------------------------------------------------------------------
    separator("6. Indicator Computation & Scanner")

    def _indicators():
        df = md.fetch_candles("RELIANCE")
        if df is None:
            raise RuntimeError("No candle data for RELIANCE")
        df = md.compute_indicators(df)
        last = df.iloc[-1]
        return (f"RSI={last.get('RSI_14', float('nan')):.1f} "
                f"BB_lower={last.get('BB_lower', float('nan')):.2f} "
                f"ATR={last.get('ATR_14', float('nan')):.2f} "
                f"VWAP={last.get('VWAP', float('nan')):.2f}")

    check("compute_indicators(RELIANCE)", _indicators)

    def _nifty_trend():
        return md.get_nifty_trend()

    check("get_nifty_trend()", _nifty_trend)

    def _vix():
        v = md.get_india_vix()
        return f"VIX={v.get('level')} ({v.get('interpretation')}) {v.get('change_pct', 0):+.2f}%"

    check("get_india_vix()", _vix, warn_only=True)

    def _sectors():
        s = md.get_sector_performance()
        return f"{len(s)} sectors fetched: {list(s.keys())[:4]}..."

    check("get_sector_performance()", _sectors, warn_only=True)

    def _scan():
        # Scan only 5 symbols to keep the diagnostic fast
        sample = config.STOCK_UNIVERSE[:5]
        hits = md.scan_universe(sample, top_n=5)
        return f"{len(hits)} candidate(s) from {len(sample)} symbols"

    check("scan_universe (5-symbol sample)", _scan, warn_only=True)

    # ------------------------------------------------------------------
    # 7. Summary
    # ------------------------------------------------------------------
    separator()
    passed = sum(1 for _, s, _ in results if s == PASS)
    warned = sum(1 for _, s, _ in results if s == WARN)
    failed = sum(1 for _, s, _ in results if s == FAIL)

    print(f"\n  Results: {passed} passed  |  {warned} warnings  |  {failed} failed\n")

    if failed:
        print("  FAILED tests:")
        for name, status, detail in results:
            if status == FAIL:
                print(f"    • {name}: {detail}")
        print()
        print("  Fix the failures above before starting the bot.")
        sys.exit(1)
    elif warned:
        print("  Warnings (non-critical — bot will run but some features may be limited):")
        for name, status, detail in results:
            if status == WARN:
                print(f"    • {name}: {detail}")
        print()
        print("  All critical checks passed. Bot is ready for dry run.")
    else:
        print("  All checks passed. Bot is ready for dry run.")

    print()


if __name__ == "__main__":
    main()
