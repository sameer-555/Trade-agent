"""
market_briefing.py — Daily pre-market intelligence briefing.

Runs at 9:00am IST each morning (before the first agent cycle).
Synthesizes macro context, sector momentum, and rolling 60-day backtest profiles
into a ranked opportunity list that Claude reads every cycle.

Saves:  market_briefing.json
Manual: python3 market_briefing.py
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import config
import market_data
import weekly_backtest

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")
BRIEFING_FILE = Path("market_briefing.json")


def generate_briefing() -> dict:
    """
    Generate today's market briefing and save to market_briefing.json.
    Returns the briefing dict. Safe to call multiple times — idempotent for the day.
    """
    now = datetime.now(IST)
    logger.info("Generating morning market briefing (%s)...", now.strftime("%H:%M IST"))

    # Fetch all macro data in one pass
    nifty_trend = market_data.get_nifty_trend()
    india_vix   = market_data.get_india_vix()
    sector_perf = market_data.get_sector_performance()
    regime      = market_data.get_market_regime()
    profiles    = weekly_backtest.load_profiles()

    vix_level   = india_vix.get("level") if india_vix else None
    regime_name = regime.get("regime", "choppy")

    # Prime the VIX-adaptive ATR multiplier for today's scans
    market_data.set_vix_level(vix_level)

    # ------------------------------------------------------------------
    # Sector classification
    # ------------------------------------------------------------------
    focus_sectors   = []
    avoid_sectors   = []
    neutral_sectors = []

    for sector, data in sector_perf.items():
        chg = data.get("change_pct", 0)
        if chg > 0.3:
            focus_sectors.append({"sector": sector, "change_pct": chg})
        elif chg < -0.5:
            avoid_sectors.append({"sector": sector, "change_pct": chg})
        else:
            neutral_sectors.append(sector)

    focus_sectors.sort(key=lambda x: -x["change_pct"])
    avoid_sectors.sort(key=lambda x:  x["change_pct"])
    avoid_sector_names = {s["sector"] for s in avoid_sectors}

    # ------------------------------------------------------------------
    # Opportunity ranking — backtest win rate × sector tailwind
    # ------------------------------------------------------------------
    opportunities = []

    # Rank against the LIVE universe (seed + promoted dynamic adds)
    try:
        import market_scanner
        active_universe = set(market_scanner.get_active_universe())
    except Exception:
        active_universe = set(config.STOCK_UNIVERSE)

    for symbol, profile in profiles.items():
        if profile["status"] not in ("strong", "neutral"):
            continue
        if symbol in config.MEAN_REVERSION_BLACKLIST:
            continue
        if symbol not in active_universe:
            continue

        sector      = config.SECTOR_MAP.get(symbol, "Other")
        perf_key    = config.SECTOR_TO_PERF_KEY.get(sector, "")
        sector_data = sector_perf.get(perf_key, {})
        sector_chg  = sector_data.get("change_pct", 0.0)

        # Drop stocks in a clearly falling sector unless they have a strong 65%+ edge
        if perf_key in avoid_sector_names and profile["win_rate"] < 0.65:
            continue

        # rank_score = win_rate (primary) + sector momentum bonus (minor)
        rank_score = profile["win_rate"] + sector_chg * 0.02

        opportunities.append({
            "symbol":            symbol,
            "win_rate":          profile["win_rate"],
            "avg_return_pct":    profile["avg_return_pct"],
            "setups":            profile["setups"],
            "status":            profile["status"],
            "sector":            sector,
            "sector_change_pct": round(sector_chg, 2),
            "rank_score":        round(rank_score, 4),
        })

    opportunities.sort(key=lambda x: -x["rank_score"])
    opportunities = opportunities[:20]

    # ------------------------------------------------------------------
    # Sizing tiers (informational — applied mechanically in _execute_decision)
    # ------------------------------------------------------------------
    sizing_tiers = {
        "tier1_1_2x_rr_2_0": [o["symbol"] for o in opportunities if o["win_rate"] >= 0.65],
        "tier2_1_1x_rr_1_75": [o["symbol"] for o in opportunities if 0.55 <= o["win_rate"] < 0.65],
        "tier3_1_0x_rr_1_5":  [o["symbol"] for o in opportunities if 0.45 <= o["win_rate"] < 0.55],
        "tier4_0_85x_rr_1_2": [o["symbol"] for o in opportunities if o["win_rate"] < 0.45],
    }

    # ------------------------------------------------------------------
    # Session guidance narrative
    # ------------------------------------------------------------------
    guidance_parts = []

    if regime_name == "choppy":
        mult = regime.get("size_multiplier", 1.0)
        if mult >= 1.1:
            guidance_parts.append("Very low ADX — pure ranging market, IDEAL for mean reversion. Full size.")
        else:
            guidance_parts.append("Choppy/ranging market — mean-reversion conditions good. Standard size.")
    elif regime_name == "trending_up":
        guidance_parts.append(
            "Market trending UP — counter-trend longs riskier. Favour RSI<25 setups only, reduce size 25%."
        )
    elif regime_name == "trending_down":
        guidance_parts.append("Market trending DOWN — new entries BLOCKED. Manage open positions only.")

    if vix_level is not None:
        if vix_level < 14:
            guidance_parts.append(f"VIX {vix_level:.1f} (very low) — tighter stops fine, watch for complacency.")
        elif vix_level < 18:
            guidance_parts.append(f"VIX {vix_level:.1f} (normal) — standard ATR-based stops.")
        elif vix_level < 22:
            guidance_parts.append(f"VIX {vix_level:.1f} (elevated) — ATR×1.75 stops applied automatically.")
        else:
            guidance_parts.append(f"VIX {vix_level:.1f} (high) — near block threshold. Minimal new entries.")

    if focus_sectors:
        names = ", ".join(s["sector"] for s in focus_sectors[:3])
        guidance_parts.append(f"Sector tailwind today: {names}.")
    if avoid_sectors:
        names = ", ".join(s["sector"] for s in avoid_sectors[:2])
        guidance_parts.append(f"Avoid sector dips: {names}.")

    guidance_parts.append(
        "Best entry window: 9:30–12:30 IST (5,729-setup backtest confirms morning edge)."
    )

    # ------------------------------------------------------------------
    # Assemble and save
    # ------------------------------------------------------------------
    briefing = {
        "date":             now.strftime("%Y-%m-%d"),
        "generated_at":     now.strftime("%H:%M IST"),
        "nifty_trend":      nifty_trend,
        "vix":              india_vix,
        "regime": {
            "name":            regime_name,
            "adx":             regime.get("adx"),
            "slope_pct":       regime.get("slope_pct"),
            "entry_allowed":   regime.get("entry_allowed", True),
            "size_multiplier": regime.get("size_multiplier", 1.0),
            "reason":          regime.get("reason", ""),
        },
        "sector_performance": sector_perf,
        "focus_sectors":      focus_sectors,
        "avoid_sectors":      avoid_sectors,
        "neutral_sectors":    neutral_sectors,
        "opportunities":      opportunities,
        "sizing_tiers":       sizing_tiers,
        "session_guidance":   " ".join(guidance_parts),
    }

    BRIEFING_FILE.write_text(json.dumps(briefing, indent=2))
    logger.info(
        "Briefing saved — regime=%s VIX=%s nifty=%s | focus=%s avoid=%s | %d opportunities",
        regime_name,
        f"{vix_level:.1f}" if vix_level else "N/A",
        nifty_trend,
        [s["sector"] for s in focus_sectors[:3]],
        [s["sector"] for s in avoid_sectors],
        len(opportunities),
    )
    return briefing


def load_briefing() -> dict:
    """
    Load today's market_briefing.json.
    Returns {} if not yet generated or if it was generated on a previous day.
    """
    if not BRIEFING_FILE.exists():
        return {}
    try:
        data = json.loads(BRIEFING_FILE.read_text())
        today = datetime.now(IST).strftime("%Y-%m-%d")
        if data.get("date") != today:
            return {}
        return data
    except Exception as exc:
        logger.warning("Could not load market_briefing.json: %s", exc)
        return {}


def format_for_context(briefing: dict) -> str:
    """
    Format the briefing as a compact, readable string for Claude's context.
    Called every cycle from agent._build_context().
    """
    if not briefing:
        return ""

    lines = [f"\n=== Morning Briefing ({briefing.get('generated_at', 'today')}) ==="]

    # Regime
    regime = briefing.get("regime", {})
    if regime:
        entry_ok = regime.get("entry_allowed", True)
        mult     = regime.get("size_multiplier", 1.0)
        adx      = regime.get("adx")
        lines.append(
            f"  Regime: {regime.get('name', '').upper()}"
            + (f"  ADX={adx:.1f}" if adx else "")
            + f"  size_mult={mult:.2f}"
            + ("  | ⛔ ENTRIES BLOCKED" if not entry_ok else "")
        )
        if regime.get("reason"):
            lines.append(f"  → {regime['reason']}")

    # Sector bias
    focus = briefing.get("focus_sectors", [])
    avoid = briefing.get("avoid_sectors", [])
    if focus:
        lines.append("  Focus: " + "  ".join(
            f"{s['sector']}({s['change_pct']:+.1f}%)" for s in focus[:4]
        ))
    if avoid:
        lines.append("  Avoid: " + "  ".join(
            f"{s['sector']}({s['change_pct']:+.1f}%)" for s in avoid[:3]
        ))

    # Ranked opportunity list (top 12)
    ops = briefing.get("opportunities", [])
    if ops:
        lines.append(f"  Backtest-ranked opportunities (win_rate × sector momentum):")
        for o in ops[:12]:
            if o["win_rate"] >= 0.65:
                tier = "size×1.2  R:R=2.0×"
            elif o["win_rate"] >= 0.55:
                tier = "size×1.1  R:R=1.75×"
            elif o["win_rate"] >= 0.45:
                tier = "size×1.0  R:R=1.5×"
            else:
                tier = "size×0.85 R:R=1.2×"
            lines.append(
                f"    {o['symbol']:<14} win={o['win_rate']*100:.0f}%  "
                f"avg={o['avg_return_pct']:+.3f}%  {o['sector']}({o['sector_change_pct']:+.1f}%)"
                f"  [{tier}]"
            )

    # Sizing tier summary
    tiers = briefing.get("sizing_tiers", {})
    t1 = tiers.get("tier1_1_2x_rr_2_0", [])
    t2 = tiers.get("tier2_1_1x_rr_1_75", [])
    if t1:
        lines.append(f"  Size ×1.2 / R:R 2.0 (≥65% win): {', '.join(t1[:8])}")
    if t2:
        lines.append(f"  Size ×1.1 / R:R 1.75 (55-65%):  {', '.join(t2[:8])}")

    # Guidance
    guidance = briefing.get("session_guidance", "")
    if guidance:
        lines.append(f"  Session: {guidance}")

    return "\n".join(lines)


if __name__ == "__main__":
    import logging as _logging
    _logging.basicConfig(level=_logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    b = generate_briefing()
    print(format_for_context(b))
