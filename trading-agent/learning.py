"""
learning.py — Post-market analysis and daily strategy refinement.

Runs at 4:00pm IST after the daily summary.
Pulls today's completed trades, sends them to Claude for analysis,
and stores structured lessons in strategy_notes.json.

The notes are loaded by agent.py each cycle so Claude trades
with memory of what actually worked and failed in recent sessions.
"""

import json
import logging
from datetime import datetime, date
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

from anthropic import Anthropic

import config
import journal
import market_data

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")

_anthropic = Anthropic()

STRATEGY_NOTES_FILE = "strategy_notes.json"
MAX_ROLLING_DAYS = 10   # keep last 10 days of notes

LEARNING_PROMPT = """\
You are analyzing your own trading performance to improve tomorrow's decisions.
You have access to today's completed trades — each with the signal context you
used to enter, your stated confidence, and the actual P&L outcome.

Analyze honestly:
- Which indicator combinations were actually predictive today?
- Which combinations generated false signals?
- Are there sector/stock patterns in the losses?
- Was your confidence calibrated? (high confidence → actually won?)
- What specific rules would have improved today's P&L?

Respond in this exact JSON format:
{
  "date": "YYYY-MM-DD",
  "total_trades": 5,
  "wins": 3,
  "losses": 2,
  "net_pnl": 420.50,
  "summary": "One-line summary of the day",
  "winning_patterns": [
    "RSI < 35 with MACD bullish crossover and EMA aligned — all 3 wins had this"
  ],
  "losing_patterns": [
    "MACD crossover without RSI confirmation — both losses had this"
  ],
  "sector_notes": {
    "IT": "avoid — 2 consecutive losses, signals not reliable",
    "Banking": "neutral",
    "Energy": "strong — 2/2 wins today"
  },
  "confidence_accuracy": "Calls above 0.75 won 80%, below 0.65 won 20% — trust high confidence more",
  "rules_for_tomorrow": [
    "Only buy when RSI < 35 (not 40) — the 38-40 zone was noise today",
    "Require all 3 indicators aligned for entry, not just 2",
    "Avoid IT sector",
    "Minimum confidence 0.70 before entering"
  ],
  "parameter_suggestions": {
    "rsi_buy_threshold": 35,
    "min_confidence": 0.70,
    "notes": "Tighten entry criteria — too many marginal entries today"
  }
}

If there were no trades today, return:
{"date": "YYYY-MM-DD", "total_trades": 0, "summary": "No trades today", "rules_for_tomorrow": [], "winning_patterns": [], "losing_patterns": [], "sector_notes": {}, "confidence_accuracy": "N/A", "parameter_suggestions": {}}
"""


def _load_notes() -> list[dict]:
    """Load existing rolling notes from disk."""
    path = Path(STRATEGY_NOTES_FILE)
    if not path.exists():
        return []
    try:
        with path.open() as fh:
            data = json.load(fh)
        return data if isinstance(data, list) else []
    except Exception as exc:
        logger.error("Failed to load strategy_notes.json: %s", exc)
        return []


def _save_notes(notes: list[dict]) -> None:
    """Persist rolling notes — keep only the last MAX_ROLLING_DAYS entries."""
    notes = notes[-MAX_ROLLING_DAYS:]
    try:
        with open(STRATEGY_NOTES_FILE, "w") as fh:
            json.dump(notes, fh, indent=2)
        logger.info("Strategy notes saved (%d days)", len(notes))
    except Exception as exc:
        logger.error("Failed to save strategy_notes.json: %s", exc)


def load_recent_notes(days: int = 3) -> list[dict]:
    """
    Return the most recent N days of strategy notes.
    Called by agent.py to include in Claude's trading context.
    """
    notes = _load_notes()
    return notes[-days:] if notes else []


def _build_trade_summary(trades: list[dict]) -> str:
    """Format today's trades into a compact block for the analysis prompt."""
    if not trades:
        return "No trades completed today."

    lines = [f"Today's completed trades ({len(trades)} total):"]
    lines.append(f"{'Time':<6}  {'Symbol':<12}  {'Qty':>4}  {'Conf':>5}  {'P&L':>9}  Signal")
    lines.append("─" * 70)
    for t in trades:
        pnl = t.get("outcome_pnl")
        pnl_str = f"₹{pnl:+.2f}" if pnl is not None else "unknown"
        # Extract just the first ~80 chars of reasoning (key signals only)
        reasoning = t.get("reasoning", "")[:80]
        lines.append(
            f"{t.get('timestamp','')[11:16]:<6}  {t.get('symbol',''):<12}  "
            f"{t.get('quantity',0):>4}  {t.get('confidence',0):>5.2f}  "
            f"{pnl_str:>9}  {reasoning}"
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Bandit-style signal weight learning
# ---------------------------------------------------------------------------

_SIGNAL_WEIGHTS_FILE = Path("signal_weights.json")
_ALL_SIGNALS = [
    "bb_touch", "stoch_crossover", "stoch_oversold",
    "rsi_lt25", "rsi_lt30", "rsi_30_40", "rsi_40_45",
    "macd_bullish", "below_vwap", "ema_bullish",
    "vol_gt2x", "vol_1_5_2x", "daily_bullish",
]


def _signal_present(signals: dict, name: str) -> bool:
    """Derive boolean presence of a named signal bucket from a raw signals dict."""
    rsi = signals.get("rsi", 50.0)
    vol = signals.get("vol_ratio", 1.0)
    stoch_k = signals.get("stoch_k", 50.0)
    vwap = signals.get("vwap", 0.0)
    close = signals.get("close", 0.0)
    checks: dict[str, bool] = {
        "bb_touch":        bool(signals.get("bb", False)),
        "stoch_crossover": bool(signals.get("stoch_cross", False)),
        "stoch_oversold":  stoch_k < 20 and not signals.get("stoch_cross", False),
        "rsi_lt25":        rsi < 25,
        "rsi_lt30":        25 <= rsi < 30,
        "rsi_30_40":       30 <= rsi < 40,
        "rsi_40_45":       40 <= rsi < 45,
        "macd_bullish":    bool(signals.get("macd_bull", False)),
        "below_vwap":      vwap > 0 and close > 0 and close <= vwap * 1.003,
        "ema_bullish":     bool(signals.get("ema_bull", False)),
        "vol_gt2x":        vol >= 2.0,
        "vol_1_5_2x":      1.5 <= vol < 2.0,
        "daily_bullish":   bool(signals.get("daily_bull", False)),
    }
    return checks.get(name, False)


def update_signal_weights() -> dict:
    """
    Compute per-signal win rates across all journaled trades and adjust the
    scanner's score multipliers accordingly.

    Algorithm (conservative bandit update):
      1. Require ≥30 total trades and ≥15 per signal before touching any weight.
      2. lift = signal_win_rate − baseline_win_rate  (∈ [-1, 1])
      3. raw_weight = 1.0 + lift × 0.8
      4. new_weight = old × 0.7 + raw × 0.3  (heavy dampening — avoids noise overfitting)
      5. Clamp to [0.4, 2.0]

    Returns a summary dict of changed weights (empty if nothing changed / too few trades).
    """
    MIN_TOTAL = 30
    MIN_PER_SIGNAL = 15
    DAMPEN = 0.7
    LIFT_SCALE = 0.8
    W_MIN, W_MAX = 0.4, 2.0

    trades = journal.get_all_closed_trades_with_signals()
    if len(trades) < MIN_TOTAL:
        logger.info(
            "Bandit weights: %d/%d trades — not enough data yet, skipping update",
            len(trades), MIN_TOTAL,
        )
        return {}

    # Load current weights
    try:
        current = json.loads(_SIGNAL_WEIGHTS_FILE.read_text()) if _SIGNAL_WEIGHTS_FILE.exists() else {}
    except Exception:
        current = {}

    total = len(trades)
    wins_total = sum(1 for t in trades if t["outcome_pnl"] > 0)
    baseline_rate = wins_total / total

    new_weights = {}
    changes = {}

    for sig in _ALL_SIGNALS:
        with_sig = [t for t in trades if _signal_present(t["signals"], sig)]
        n = len(with_sig)
        if n < MIN_PER_SIGNAL:
            new_weights[sig] = current.get(sig, 1.0)
            continue

        win_rate = sum(1 for t in with_sig if t["outcome_pnl"] > 0) / n
        lift = win_rate - baseline_rate
        raw_w = 1.0 + lift * LIFT_SCALE
        old_w = float(current.get(sig, 1.0))
        new_w = round(max(W_MIN, min(W_MAX, old_w * DAMPEN + raw_w * (1 - DAMPEN))), 3)
        new_weights[sig] = new_w
        if abs(new_w - old_w) >= 0.02:
            changes[sig] = {"old": round(old_w, 3), "new": new_w,
                            "win_rate": round(win_rate * 100, 1), "n": n}

    if changes:
        new_weights["updated"] = datetime.now(IST).date().isoformat()
        new_weights["total_trades"] = total
        new_weights["baseline_win_rate"] = round(baseline_rate * 100, 1)
        try:
            _SIGNAL_WEIGHTS_FILE.write_text(json.dumps(new_weights, indent=2))
            market_data.reload_signal_weights()
            logger.info("Bandit weights updated: %s", changes)
        except Exception as exc:
            logger.error("Failed to save signal_weights.json: %s", exc)
    else:
        logger.info("Bandit weights: no meaningful changes (baseline win rate %.1f%%)", baseline_rate * 100)

    return changes


def run_daily_learning() -> Optional[dict]:
    """
    Main entry point — analyze today's trades and generate strategy notes.
    Returns the lessons dict on success, None on failure.
    Called from main.py at 4:00pm.
    """
    today_str = datetime.now(IST).date().isoformat()
    logger.info("Daily learning cycle start for %s", today_str)

    # Check if we already ran learning today
    existing = _load_notes()
    if existing and existing[-1].get("date") == today_str:
        logger.info("Learning already ran today — skipping")
        return existing[-1]

    # Pull today's closed trades
    daily = journal.get_daily_summary()
    trades = _get_today_closed_trades()

    trade_summary = _build_trade_summary(trades)
    rolling_context = _build_rolling_context(existing)

    user_message = (
        f"{trade_summary}\n\n"
        f"Today's stats: {daily.get('wins', 0)}W / {daily.get('losses', 0)}L  "
        f"Net P&L: ₹{daily.get('realized_pnl', 0):+.2f}\n\n"
        f"{rolling_context}"
    )

    try:
        response = _anthropic.messages.create(
            model=config.CLAUDE_ROUTINE_MODEL,
            max_tokens=4096,
            system=LEARNING_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )
        try:
            journal.log_api_call(config.CLAUDE_ROUTINE_MODEL,
                                 response.usage.input_tokens, response.usage.output_tokens)
        except Exception:
            pass
        text = response.content[0].text.strip()

        # Extract JSON — handle markdown fences and stray text
        start = text.find("{")
        end = text.rfind("}") + 1
        if start == -1 or end == 0:
            logger.error("Learning: no JSON object found in response")
            return None
        text = text[start:end]

        lessons: dict = json.loads(text)
        lessons["date"] = today_str

        # Append and persist
        existing.append(lessons)
        _save_notes(existing)

        logger.info(
            "Learning complete: %dW/%dL | Net ₹%.2f | %d rules for tomorrow",
            lessons.get("wins", 0),
            lessons.get("losses", 0),
            lessons.get("net_pnl", 0),
            len(lessons.get("rules_for_tomorrow", [])),
        )

        # Run bandit weight update — requires 30+ trades across all days
        weight_changes = update_signal_weights()
        if weight_changes:
            lessons["signal_weight_changes"] = weight_changes

        return lessons

    except json.JSONDecodeError as exc:
        logger.error("Learning: Claude response was not valid JSON: %s", exc)
        return None
    except Exception as exc:
        logger.error("Learning cycle failed: %s", exc)
        return None


def _get_today_closed_trades() -> list[dict]:
    """Return today's closed trades from the journal (no row limit)."""
    try:
        return journal.get_trades_by_date()
    except Exception as exc:
        logger.error("Could not fetch today's trades: %s", exc)
        return []


def _build_rolling_context(notes: list[dict]) -> str:
    """Build a brief summary of recent days for Claude's analysis context."""
    if not notes:
        return ""
    recent = notes[-3:]
    lines = ["Recent trading history (for pattern context):"]
    for n in recent:
        rules = "; ".join(n.get("rules_for_tomorrow", []))
        lines.append(
            f"  {n.get('date')}: {n.get('summary', '')} | "
            f"Rules set: {rules or 'none'}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# R:R health metrics — validates fix #3 (1R partial / 2.5R target)
# ---------------------------------------------------------------------------
#
# We can't see intraday bar peaks, so we infer +1R touch from:
#   partial_booked=1 → definitely touched +1R (partial fires at +1R)
#   OR exit_price >= entry + (entry - stop_loss) → exited at or above +1R
#
# Runner reached target: among partial-booked trades, was the runner's final
# exit_price >= target (which is set to entry + 2.5R for new model trades)?
#
# These two numbers tell us whether fix #3's assumptions hold up live.
# Healthy target: ≥25% reach +1R, ≥35% of runners hit 2.5R.


def compute_rr_health(lookback_n: int = 20) -> dict:
    """
    Compute R:R execution metrics over the last N closed trades and all-time.

    Returns:
        {
          "recent": {"sample": N, "pct_1r": float, "pct_target": float, "n_with_runner": int},
          "alltime": same keys,
        }
    Values are percentages (0-100). Returns zeros for empty samples.
    """
    import sqlite3
    conn = sqlite3.connect(config.DB_FILE)
    conn.row_factory = sqlite3.Row

    base_query = """
        SELECT entry_price, stop_loss, target, exit_price, partial_booked
        FROM trades
        WHERE status = 'closed'
          AND action = 'buy'
          AND entry_price IS NOT NULL
          AND stop_loss IS NOT NULL
          AND exit_price IS NOT NULL
          AND stop_loss < entry_price
        ORDER BY timestamp DESC
    """

    def stats(rows) -> dict:
        if not rows:
            return {"sample": 0, "pct_1r": 0.0, "pct_target": 0.0, "n_with_runner": 0}

        touched_1r = 0
        with_runner = 0
        runner_hit_target = 0

        for r in rows:
            e   = float(r["entry_price"])
            s   = float(r["stop_loss"])
            x   = float(r["exit_price"])
            tgt = float(r["target"] or 0)
            partial = bool(r["partial_booked"])
            risk = e - s

            if partial or (risk > 0 and x >= e + risk):
                touched_1r += 1

            if partial:
                with_runner += 1
                if tgt > 0 and x >= tgt:
                    runner_hit_target += 1

        n = len(rows)
        return {
            "sample":         n,
            "pct_1r":         round(100.0 * touched_1r / n, 1),
            "pct_target":     round(100.0 * runner_hit_target / with_runner, 1) if with_runner else 0.0,
            "n_with_runner":  with_runner,
        }

    recent_rows  = conn.execute(base_query + " LIMIT ?", (lookback_n,)).fetchall()
    alltime_rows = conn.execute(base_query).fetchall()
    conn.close()

    return {
        "recent":  stats(recent_rows),
        "alltime": stats(alltime_rows),
    }


def format_rr_health_block(metrics: dict) -> str:
    """Format the dict from compute_rr_health() into a 2-line HTML block."""
    r = metrics.get("recent", {})
    a = metrics.get("alltime", {})

    if r.get("sample", 0) == 0:
        return "📊 R:R health: no closed trades yet"

    icon_1r     = "🟢" if r["pct_1r"]     >= 25 else "🟡" if r["pct_1r"]     >= 15 else "🔴"
    icon_target = "🟢" if r["pct_target"] >= 35 else "🟡" if r["pct_target"] >= 20 else "🔴"

    return (
        f"{icon_1r} +1R reached: <b>{r['pct_1r']:.0f}%</b> "
        f"(last {r['sample']}, all-time {a.get('pct_1r', 0):.0f}%)\n"
        f"{icon_target} Runners → 2.5R target: <b>{r['pct_target']:.0f}%</b> "
        f"(of {r['n_with_runner']} partials, all-time {a.get('pct_target', 0):.0f}%)"
    )
