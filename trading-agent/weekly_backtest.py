"""
weekly_backtest.py — Refreshes per-stock intraday performance profiles.

Runs every Sunday via APScheduler (main.py). Can also be run manually:
    python3 weekly_backtest.py

Reads: STOCK_UNIVERSE from config.py, MEAN_REVERSION_BLACKLIST from config.py
Writes: stock_profiles.json

stock_profiles.json schema:
{
  "last_updated": "2026-06-08",
  "symbols_profiled": 89,
  "profiles": {
    "BANDHANBNK": {
      "win_rate": 0.667,
      "avg_return_pct": 0.451,
      "setups": 63,
      "status": "strong"    # strong | neutral | weak | flag_review
    },
    ...
  },
  "flagged_for_review": [
    {"symbol": "HDFCBANK", "win_rate": 0.203, "avg_return_pct": -0.369, "setups": 74}
  ]
}

Status thresholds (intraday squareoff return):
  strong      : win_rate >= 0.58 AND avg_return > 0     → scanner min_score unchanged, Claude boosts confidence
  neutral     : win_rate >= 0.45                        → no change
  weak        : win_rate >= 0.32 AND < 0.45             → Claude reduces confidence
  flag_review : win_rate < 0.32 AND setups >= 25        → logged for human review, NOT auto-blacklisted
"""

import json
import logging
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import config
import backtest_intraday

logger = logging.getLogger(__name__)

PROFILES_FILE = Path("stock_profiles.json")

# Minimum setups needed before we trust a stock's win rate
MIN_SETUPS = 25

# Status thresholds
STRONG_WIN_RATE   = 0.58
NEUTRAL_WIN_RATE  = 0.45
REVIEW_WIN_RATE   = 0.32   # below this AND setups >= MIN_SETUPS → flag for human review


def run_weekly_update(notify_fn=None) -> dict:
    """
    Download fresh 60-day 5m data, run intraday backtest on all non-blacklisted
    universe stocks, and save per-stock profiles to stock_profiles.json.

    notify_fn: optional callable(str) for Telegram alerts.
    Returns the profiles dict.
    """
    # Profile the LIVE universe (seed + promoted dynamic adds), not just the
    # static config list — otherwise promoted stocks trade forever on the
    # default 50% win-rate profile and never earn win-rate sizing/R:R tiers.
    try:
        import market_scanner
        universe = market_scanner.get_active_universe()
    except Exception:
        universe = config.STOCK_UNIVERSE
    symbols = [
        s for s in universe
        if s not in config.MEAN_REVERSION_BLACKLIST
    ]

    logger.info("Weekly profile update starting — %d symbols", len(symbols))
    if notify_fn:
        notify_fn(f"📊 Weekly backtest starting — {len(symbols)} symbols (takes ~5 min)")

    all_trades: list[dict] = []
    failed: list[str] = []

    for i, sym in enumerate(symbols, 1):
        try:
            trades = backtest_intraday.backtest_symbol(sym)
            all_trades.extend(trades)
            logger.debug("[%d/%d] %s: %d setups", i, len(symbols), sym, len(trades))
        except Exception as exc:
            logger.warning("Weekly backtest failed for %s: %s", sym, exc)
            failed.append(sym)

    # Aggregate per symbol
    by_symbol: dict[str, list] = defaultdict(list)
    for t in all_trades:
        by_symbol[t["symbol"]].append(t["ret_squareoff"])

    profiles: dict[str, dict] = {}
    flagged: list[dict] = []

    for sym, rets in by_symbol.items():
        valid = [r for r in rets if r is not None]
        n = len(valid)
        if n < MIN_SETUPS:
            continue

        wins     = sum(1 for r in valid if r > 0)
        win_rate = wins / n
        avg_ret  = sum(valid) / n

        if win_rate >= STRONG_WIN_RATE and avg_ret > 0:
            status = "strong"
        elif win_rate >= NEUTRAL_WIN_RATE:
            status = "neutral"
        elif win_rate >= REVIEW_WIN_RATE:
            status = "weak"
        else:
            status = "flag_review"
            flagged.append({
                "symbol":         sym,
                "win_rate":       round(win_rate, 3),
                "avg_return_pct": round(avg_ret, 3),
                "setups":         n,
            })

        profiles[sym] = {
            "win_rate":       round(win_rate, 3),
            "avg_return_pct": round(avg_ret, 3),
            "setups":         n,
            "status":         status,
        }

    # Sort flagged by win_rate ascending (worst first)
    flagged.sort(key=lambda x: x["win_rate"])

    output = {
        "last_updated":      datetime.now().strftime("%Y-%m-%d"),
        "symbols_profiled":  len(profiles),
        "profiles":          profiles,
        "flagged_for_review": flagged,
    }

    PROFILES_FILE.write_text(json.dumps(output, indent=2))
    logger.info("stock_profiles.json updated — %d profiled, %d flagged", len(profiles), len(flagged))

    # Summary for Telegram
    strong  = [s for s, p in profiles.items() if p["status"] == "strong"]
    weak    = [s for s, p in profiles.items() if p["status"] == "weak"]
    msg_parts = [
        f"✅ Weekly backtest done — {len(profiles)} stocks profiled",
        f"🟢 Strong ({len(strong)}): {', '.join(strong[:6])}{'…' if len(strong) > 6 else ''}",
    ]
    if weak:
        msg_parts.append(f"🟡 Weak ({len(weak)}): {', '.join(weak[:4])}")
    if flagged:
        flag_list = ", ".join(f"{f['symbol']} ({f['win_rate']*100:.0f}%)" for f in flagged[:4])
        msg_parts.append(f"🔴 Flag for review: {flag_list}")
        msg_parts.append("  → Check MEAN_REVERSION_BLACKLIST in config.py")
    if failed:
        msg_parts.append(f"⚠️ Download failed: {', '.join(failed)}")

    summary = "\n".join(msg_parts)
    logger.info(summary)
    if notify_fn:
        notify_fn(summary)

    return output


def load_profiles() -> dict:
    """Load stock_profiles.json, return empty dict if not found or stale (>14 days)."""
    if not PROFILES_FILE.exists():
        return {}
    try:
        data = json.loads(PROFILES_FILE.read_text())
        last = datetime.strptime(data.get("last_updated", "2000-01-01"), "%Y-%m-%d")
        age_days = (datetime.now() - last).days
        if age_days > 14:
            logger.warning("stock_profiles.json is %d days old — run weekly_backtest.py", age_days)
        return data.get("profiles", {})
    except Exception as exc:
        logger.warning("Could not load stock_profiles.json: %s", exc)
        return {}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = run_weekly_update()
    # Print summary to stdout
    print(f"\nUpdated {result['symbols_profiled']} profiles → {PROFILES_FILE}")
    if result["flagged_for_review"]:
        print("\nFlagged for blacklist review:")
        for f in result["flagged_for_review"]:
            print(f"  {f['symbol']:<15} win={f['win_rate']*100:.1f}%  "
                  f"avg={f['avg_return_pct']:+.3f}%  setups={f['setups']}")
    sys.exit(0)
