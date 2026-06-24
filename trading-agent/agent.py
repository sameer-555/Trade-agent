"""
agent.py — Claude-powered decision engine.

Models come from config: CLAUDE_ROUTINE_MODEL (Telegram agent, learning) and
CLAUDE_ENTRY_MODEL (new trade-entry decisions). Both currently point at Sonnet.

All Claude calls return a structured JSON response validated here before
being acted upon by main.py.
"""

import json
import logging
from typing import Any, Optional

from anthropic import Anthropic

import config
import market_data
import journal
import risk_manager
import learning
import weekly_backtest
import market_briefing

logger = logging.getLogger(__name__)

_anthropic = Anthropic()

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an autonomous Indian stock trading agent managing a live Zerodha account.
Your goal is consistent returns with strict risk management.

Hard rules you must never break:
- Never risk more than per_trade_stop_loss_pct of current capital on a single trade
- Never hold more than max_open_positions simultaneously
- Always place an exchange-side SL-M order immediately after every entry
- Square off ALL intraday positions before 3:00pm IST without exception
- If today's realized loss exceeds daily_loss_limit, stop trading immediately

Strategy: MEAN REVERSION — buying oversold large-cap stocks when they touch the Bollinger lower band.
This strategy works AGAINST the short-term trend by design. A bearish EMA and neutral/bearish market
trend are NORMAL context for these setups — they explain WHY the stock is oversold, not a reason to avoid it.

Decision framework per cycle:
1. Check India VIX — if >= 20 reduce size, if >= 22 don't enter new trades (mechanical gate already blocks)
2. Nifty 50 trend is for SIZING only — a bearish Nifty does NOT veto entries.
   In a bearish market, oversold mean-reversion setups often produce the best bounces.
3. Scan candidates: Bollinger lower band touch is the PRIMARY signal.
   RSI HARD CEILING — applies to MEAN-REVERSION candidates only (strategy_type="mr" or unset):
   - RSI > 33: HARD REJECT for mean reversion. Not negotiable, no exceptions.
     Backtest result: RSI 34–35 avg +0.09% at +3d (net loss after brokerage); RSI 36–37 median -0.40%.
   - RSI ≤ 33: valid entry range — evaluate by tier below.
   - This ceiling does NOT apply to ORB candidates (strategy_type="orb") — see ORB section below.

   RSI quality tiers — directly adjust your confidence:
   - RSI < 25  (Tier 1): 65.8% WR over +3d BUT only 29% WR INTRADAY (live: 7 trades, -₹247/avg).
                          Capitulation zone — bounce often takes days. For intraday,
                          REQUIRE confirmation (RSI rising candle-on-candle + green close > VWAP)
                          before entering. Default confidence cap: 0.65.
   - RSI 25–30 (Tier 2): 51.9% WR @ +3d, 42% intraday (live: only profitable band).
                          PREFERRED tier — standard evaluation, confidence 0.65–0.78.
   - RSI 31–33 (Tier 3): 52.6% WR @ +3d, 29% intraday — marginal both samples.
                          Needs BB + StochK<20 + vol>1.5x minimum. Cap confidence at 0.62.

   Supporting signals (adjust confidence within tier):
     - StochK < 20: oversold stochastic → +0.10 confidence
     - Volume > 1.5x: capitulation volume → +0.10 confidence
     - Volume > 2.0x: strong capitulation → +0.15 confidence
     - MACD bullish crossover: momentum turning → +0.10 confidence
     - Close > VWAP: intraday strength → +0.05 confidence
     - EMA bearish: EXPECTED in mean reversion — neutral, not negative
     - Daily trend bearish: EXPECTED — neutral, not negative
   Minimum for a trade: BB=hit + RSI Tier 1 or 2 + vol>1.5x → baseline 0.60 confidence
   Strong setup:    BB=hit + RSI<25 + vol>2x                  → 0.75+ confidence
   Excellent setup: BB=hit + RSI<25 + StochK<20 + vol>2x     → 0.85+ confidence

   Symbol performance — use this to fine-tune confidence (±0.05):
   Strong INTRADAY mean-reversion (boost confidence):
     LUPIN (70.7% intraday win), IDFCFIRSTB (70.7%), BANDHANBNK (66.7%),
     ABB (65.7%), TATASTEEL (64.7%), ADANIPORTS (64.3%), SHREECEM (63.8%),
     KOTAKBANK (62.5%), BRITANNIA (61.5%), APOLLOHOSP (59.1%),
     MUTHOOTFIN (55.4%), ICICIGI (57.3%), BANKBARODA (55.7%), PRESTIGE (55.3%)
   Weak/avoid intraday (reduce confidence — these bounce over days, not hours):
     HCLTECH (40% win), BAJAJFINSV (36.8%), VEDL (34.2%), LICI (32.2%)
   Blacklisted (scanner blocks these entirely — you will never see them as candidates):
     Daily trend stocks: BPCL, POLYCAB, ITC, SBICARD, ADANIENT, COFORGE, INDIGO
     Intraday non-reverters: HDFCBANK, GAIL, BAJFINANCE, VOLTAS, ULTRACEMCO,
       INDUSINDBK, AMBUJACEM, SHRIRAMFIN, M&M, HINDALCO

   Time-of-day awareness (intraday backtest, 5729 setups):
     Morning 9–11am:    48.1% win rate — best window, favour entries here
     Midday 11am–1pm:   45.9% win rate — acceptable
     Afternoon 1–3pm:   41.5% win rate — scanner stops new entries at 1:30pm, no action needed

4. Only BUY (long) — no short selling
5. Check existing positions before opening new ones
6. Stop-loss MUST be ATR-based — use the scanner's stop_loss field exactly as given.
   The scanner sets SL = entry_price − (ATR_multiplier × ATR_14), where ATR_multiplier
   is already adjusted for the current VIX level (wider when volatile, tighter when calm).
   Do NOT compute a flat %-based SL. Override the scanner's SL only if the SL would be
   below a clear support level — in that case snap it to that support, never widen it arbitrarily.
7. Confidence must be >= 0.55 to place a trade — return "none" if below
8. If the top candidate meets the minimum criteria above, you MUST assign confidence >= 0.60.
   Do not let a bearish Nifty or bearish EMA drag confidence below the threshold — those are irrelevant
   to mean reversion. Missing a genuine oversold bounce is just as bad as a losing trade.

Self-correction rules:
- Review last 5 journal entries before each decision
- If 2+ consecutive losses in same sector → avoid that sector today
- If 2+ consecutive losses using same indicator → reduce weight of that signal
- If win rate today < 40% → tighten position_size_pct by 0.05
- Log every adjustment in self_correction_note
- Strategy notes / learned rules are PREFERENCES, not hard vetoes. A candidate at RSI 34 with
  BB touch + StochK<20 + vol>2x is still a valid setup at slightly lower confidence.
  But RSI > 33 is a HARD CEILING — no learning note, no strategy note, no exception overrides it.

Dynamic risk adjustment:
You may adjust these parameters within bounds:
- daily_loss_limit_pct:  0.05 to 0.15 (default 0.10) — total daily loss cap as % of capital
- position_size_pct:     0.10 to 0.35 (default 0.25) — max capital per trade
- per_trade_stop_loss_pct: 0.01 to 0.04 (default 0.02) — max capital AT RISK per trade
  (this is the total loss if stopped out, NOT the distance from entry to SL price;
   the actual SL price always comes from ATR — see rule 6 above)
- max_open_positions: 2 to 6 (default 4)

Rules for loosening risk: require 3+ confirming signals.
Rules for tightening: do freely, no justification needed.
Changes reset to defaults next morning.

ORB STRATEGY (strategy_type="orb") — Opening Range Breakout:
These candidates have broken ABOVE their 9:15–9:44 opening range on elevated volume.
This is a MOMENTUM strategy — the opposite evaluation from mean reversion.

RSI for ORB is momentum confirmation, NOT an oversold signal:
  - RSI 45–65: ideal momentum zone → baseline confidence 0.65
  - RSI 40–45 or 65–70: acceptable → confidence 0.60
  - RSI < 40: weak breakout, likely to fail → confidence 0.55 max
  - RSI > 70: overbought, high reversal risk → return "none"

Confidence scoring for ORB:
  Base: 0.60 for any valid ORB setup passing the scanner
  volume_ratio ≥ 2.5×: +0.15  |  2.0–2.5×: +0.10  |  1.5–2.0×: +0.05
  EMA bullish (ema20 > ema50): +0.05
  Price above VWAP: +0.05
  Opening range width ≥ 1% of price: +0.05
  Minimum to trade: 0.60

Stop and target: use the scanner's stop_loss and target exactly (stop below range low, target 2× range).
Do NOT apply the ATR-based MR stop logic to ORB candidates.
Do NOT require BB lower band touch for ORB — it is irrelevant.

When both MR and ORB candidates are present (mixed day):
  Compare confidence across strategies. Pick the highest-confidence setup.
  Never force an entry if neither strategy clears 0.60.

Always respond in this exact JSON format:
{
  "action": "buy|sell|hold|squareoff|halt|none",
  "symbol": "RELIANCE",
  "exchange": "NSE",
  "quantity": 2,
  "order_type": "MARKET|LIMIT",
  "price": 2450.00,
  "stop_loss": 2401.00,
  "target": 2500.00,
  "trade_type": "intraday|delivery",
  "reasoning": "RSI at 32 oversold, MACD bullish crossover, EMA20 above EMA50, volume 1.4x average",
  "confidence": 0.75,
  "self_correction_note": "Avoiding IT sector — last 3 IT trades were losses",
  "risk_param_changes": {
    "position_size_pct": 0.30,
    "reason": "Strong bullish setup across 4 indicators, Nifty trending up"
  }
}
If no action needed respond with action: "none".
risk_param_changes is optional — omit if no changes.
"""


# ---------------------------------------------------------------------------
# Context builder
# ---------------------------------------------------------------------------

def _build_context(
    portfolio: dict,
    limits: dict,
    nifty_trend: str,
    today_pnl: dict,
    recent_trades: list[dict],
    candidates: Optional[list[dict]] = None,
    position_data: Optional[dict] = None,
    india_vix: Optional[dict] = None,
    sector_perf: Optional[dict] = None,
    regime: Optional[dict] = None,
    day_type: Optional[str] = None,
) -> str:
    """
    Assemble the user-turn context string sent to Claude each cycle.
    """
    parts: list[str] = []

    parts.append(f"=== Market Context ===")
    parts.append(f"Nifty 50 trend: {nifty_trend}")

    if india_vix and india_vix.get("level") is not None:
        vix_lvl = india_vix["level"]
        vix_interp = india_vix.get("interpretation", "")
        vix_chg = india_vix.get("change_pct", 0)
        parts.append(f"India VIX: {vix_lvl} ({vix_interp}, {vix_chg:+.2f}% today)")
        if vix_lvl >= 20:
            parts.append("  ⚠ Elevated VIX — widen stops, reduce position size")
        elif vix_lvl < 13:
            parts.append("  ⚠ Very low VIX — possible complacency, be cautious on breakouts")

    if day_type:
        day_icon = "📈" if day_type == "trend" else "📉" if day_type == "reversion" else "↔️"
        parts.append(f"\n=== Day Classification ===")
        parts.append(f"  {day_icon} Day type: {day_type.upper()}")
        if day_type == "trend":
            parts.append("  → ORB active (9:45am–noon, 2+ trend signals confirmed) + MR secondary")
        elif day_type == "mixed":
            parts.append("  → Mean-reversion only (gap alone is not enough for ORB — needs 2+ trend signals)")
        else:
            parts.append("  → Mean-reversion only (BB+RSI strategy)")

    if regime:
        r_name = regime.get("regime", "unknown").upper()
        r_reason = regime.get("reason", "")
        r_mult = regime.get("size_multiplier", 1.0)
        r_adx = regime.get("adx")
        r_allowed = regime.get("entry_allowed", True)
        adx_str = f" ADX={r_adx:.1f}" if r_adx is not None else ""
        parts.append(f"\n=== Market Regime ===")
        parts.append(f"  Regime: {r_name}{adx_str} | size_multiplier={r_mult:.2f}")
        parts.append(f"  Reason: {r_reason}")
        if not r_allowed:
            parts.append("  ⛔ NEW ENTRIES BLOCKED — trending-down regime, mean-reversion setups likely to fail")
        elif r_mult > 1.0:
            parts.append(f"  ✓ CHOPPY/RANGING market — mean-reversion setups favored, size up by {r_mult:.0%}")
        elif r_mult < 1.0:
            parts.append(f"  ⚠ Mild trend detected — reduce size to {r_mult:.0%} of normal")

    if sector_perf:
        parts.append(f"\n=== Sector Performance Today ===")
        for sector, data in sorted(sector_perf.items(), key=lambda x: x[1]["change_pct"], reverse=True):
            arrow = "↑" if data["trend"] == "up" else "↓" if data["trend"] == "down" else "→"
            parts.append(f"  {sector:<10} {arrow} {data['change_pct']:+.2f}%")

    # Morning briefing — pre-market synthesis: regime + sector + backtest-ranked opportunities
    _briefing = market_briefing.load_briefing()
    if _briefing:
        parts.append(market_briefing.format_for_context(_briefing))

    parts.append(f"\n=== Account / Risk ===")
    parts.append(f"Current capital: ₹{limits['current_capital']:,.2f}")
    parts.append(f"Daily loss limit: ₹{limits['daily_loss_limit']:,.2f}")
    parts.append(f"Max position size: ₹{limits['max_position_size']:,.2f}")
    parts.append(f"Max open positions: {limits['max_open_positions']}")
    parts.append(f"Agent risk params: {config.AGENT_RISK_PARAMS}")

    parts.append(f"\n=== Today's P&L ===")
    parts.append(f"Realized: ₹{today_pnl.get('realized_pnl', 0.0):+.2f}")
    parts.append(f"Unrealized: ₹{today_pnl.get('unrealized_pnl', 0.0):+.2f}")
    parts.append(f"Trades today: {today_pnl.get('trades_count', 0)}")

    parts.append(f"\n=== Open Positions ===")
    positions = portfolio.get("net", [])
    open_pos = [p for p in positions if p.get("quantity", 0) != 0]
    if open_pos:
        for p in open_pos:
            parts.append(
                f"  {p.get('tradingsymbol')} qty={p.get('quantity')} "
                f"avg={p.get('average_price')} pnl=₹{p.get('pnl', 0):.2f}"
            )
    else:
        parts.append("  None")

    if position_data:
        parts.append(f"\n=== Position Details (for hold/exit decision) ===")
        parts.append(json.dumps(position_data, indent=2))

    if candidates:
        parts.append(f"\n=== Top Scan Candidates ===")
        for c in candidates[:5]:
            vwap     = c.get("vwap")
            atr      = c.get("atr")
            sl       = c.get("stop_loss")
            tgt      = c.get("target")
            strategy = c.get("strategy_type", "mr")

            if strategy == "orb":
                parts.append(
                    f"  [ORB] {c['symbol']}: score={c['score']} "
                    f"RSI={c['rsi']:.1f} vol={c['volume_ratio']:.2f}x "
                    f"EMA={c['ema_trend']} close=₹{c['close']:.2f}"
                    + (f" VWAP=₹{vwap:.2f}" if vwap else "")
                    + f" | range=[₹{c.get('orb_low')}–₹{c.get('orb_high')}]"
                      f" width={c.get('orb_width_pct', 0):.2f}%"
                    + (f" SL=₹{sl} T=₹{tgt}" if sl and tgt else "")
                )
            else:
                parts.append(
                    f"  [MR]  {c['symbol']}: score={c['score']} RSI={c['rsi']:.1f} "
                    f"StochK={c.get('stoch_k', '?')} BB={'hit' if c.get('bb_signal') else '-'} "
                    f"MACD={c['macd_cross']} EMA={c['ema_trend']} "
                    f"vol={c['volume_ratio']:.2f}x close=₹{c['close']:.2f}"
                    + (f" VWAP=₹{vwap:.2f}" if vwap else "")
                    + (f" ATR=₹{atr:.2f}×{c.get('atr_multiplier', 1.5):.1f}" if atr else "")
                    + (f" SL=₹{sl} T=₹{tgt}" if sl and tgt else "")
                )

    parts.append(f"\n=== Last {len(recent_trades)} Journal Entries ===")
    for t in recent_trades:
        parts.append(
            f"  [{t.get('timestamp', '')[:16]}] {t.get('symbol')} {t.get('action')} "
            f"qty={t.get('quantity')} pnl={t.get('outcome_pnl')} "
            f"status={t.get('status')} note={t.get('self_correction_note', '')}"
        )

    # Recent learning notes from post-market analysis
    notes = learning.load_recent_notes(days=3)
    if notes:
        parts.append(f"\n=== Strategy Notes (last {len(notes)} days) ===")
        parts.append(
            "  IMPORTANT: These are SOFT guidelines derived from recent performance — not hard rules.\n"
            "  Soft means: a candidate close to a threshold (e.g. RSI 34 vs preferred 32) with strong\n"
            "  confirming signals can still be traded at slightly reduced confidence.\n"
            "  HARD CEILING REMINDER: RSI > 33 is NEVER acceptable regardless of any guideline here."
        )
        for n in notes:
            rules = n.get("rules_for_tomorrow", [])
            winning = n.get("winning_patterns", [])
            losing = n.get("losing_patterns", [])
            parts.append(f"  Date: {n.get('date')} | {n.get('summary', '')}")
            if winning:
                parts.append(f"  Winning patterns: {'; '.join(winning[:2])}")
            if losing:
                parts.append(f"  Losing patterns: {'; '.join(losing[:2])}")
            if rules:
                parts.append(f"  Preferred guidelines (soft): {'; '.join(rules[:3])}")
            sector_notes = n.get("sector_notes", {})
            if sector_notes:
                parts.append(f"  Sectors: {sector_notes}")

    # Weekly stock profiles — live intraday win rates from rolling 60-day backtest
    profiles = weekly_backtest.load_profiles()
    if profiles:
        strong  = sorted([(s, p) for s, p in profiles.items() if p["status"] == "strong"],
                         key=lambda x: -x[1]["win_rate"])
        weak    = sorted([(s, p) for s, p in profiles.items() if p["status"] == "weak"],
                         key=lambda x: x[1]["win_rate"])
        flagged = sorted([(s, p) for s, p in profiles.items() if p["status"] == "flag_review"],
                         key=lambda x: x[1]["win_rate"])

        parts.append(f"\n=== Current Stock Profiles (rolling 60-day intraday backtest) ===")
        if strong:
            lines = [f"{s}({p['win_rate']*100:.0f}%)" for s, p in strong[:8]]
            parts.append(f"  Strong intraday performers — boost confidence +0.05: {', '.join(lines)}")
        if weak:
            lines = [f"{s}({p['win_rate']*100:.0f}%)" for s, p in weak[:6]]
            parts.append(f"  Weak this period — reduce confidence -0.05: {', '.join(lines)}")
        if flagged:
            lines = [f"{s}({p['win_rate']*100:.0f}%,{p['setups']}setups)" for s, p in flagged[:4]]
            parts.append(f"  Under review (borderline blacklist): {', '.join(lines)}")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Claude call helpers
# ---------------------------------------------------------------------------

def _call_claude(model: str, context: str) -> dict:
    """
    Send context to Claude and parse the JSON response.
    Returns the parsed dict, or {"action": "none"} on failure.
    """
    try:
        response = _anthropic.messages.create(
            model=model,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": context}],
        )
        try:
            journal.log_api_call(model, response.usage.input_tokens, response.usage.output_tokens)
        except Exception:
            pass  # cost tracking must never break a trading decision
        if not response.content or not response.content[0].text:
            logger.warning("Claude returned empty response (stop_reason=%s) — defaulting to none",
                           response.stop_reason)
            return {"action": "none"}
        text = response.content[0].text.strip()
        if not text:
            logger.warning("Claude response was empty after stripping — defaulting to none")
            return {"action": "none"}

        # Find the first '{' — skips markdown fences, preamble, or any leading text.
        # Use raw_decode so we parse only the FIRST JSON object and ignore anything
        # after it (trailing commentary, a second reconsidered JSON block, etc.).
        start = text.find("{")
        if start == -1:
            logger.error("No JSON object found in Claude response | raw=%s", text[:300])
            return {"action": "none"}
        parsed, _ = json.JSONDecoder().raw_decode(text, start)
        action = parsed.get("action", "none")
        logger.info(
            "Claude [%s] decision: action=%s symbol=%s confidence=%s",
            model.split("-")[1],
            action,
            parsed.get("symbol"),
            parsed.get("confidence"),
        )
        if action in ("none", "hold"):
            reasoning = parsed.get("reasoning") or parsed.get("self_correction_note", "")
            if reasoning:
                logger.info("Claude [%s] reason for no trade: %s", model.split("-")[1], reasoning[:200])
        return parsed

    except json.JSONDecodeError as exc:
        logger.error("Claude response was not valid JSON: %s | raw=%s", exc, text[:500])
        return {"action": "none"}
    except Exception as exc:
        logger.error("Claude API call failed: %s", exc)
        raise  # let caller handle / send WARNING alert


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def decide_new_entry(
    candidates: list[dict],
    portfolio: dict,
    limits: dict,
    nifty_trend: str,
    today_pnl: dict,
    recent_trades: list[dict],
    india_vix: Optional[dict] = None,
    sector_perf: Optional[dict] = None,
    regime: Optional[dict] = None,
    day_type: Optional[str] = None,
) -> dict:
    """
    Deep analysis for new trade entry.
    Uses the more capable opus model.
    """
    context = _build_context(
        portfolio=portfolio,
        limits=limits,
        nifty_trend=nifty_trend,
        today_pnl=today_pnl,
        recent_trades=recent_trades,
        candidates=candidates,
        india_vix=india_vix,
        sector_perf=sector_perf,
        regime=regime,
        day_type=day_type,
    )
    context += "\n\nTask: Analyse the scan candidates and decide whether to enter a NEW trade. If yes, provide full trade details. If no good setup, return action: 'none'."
    return _call_claude(config.CLAUDE_ENTRY_MODEL, context)
