"""
main.py — Entry point, scheduler, and startup/recovery logic.

Scheduling (all IST / Asia/Kolkata):
  - 9:10am daily      : reset_daily(), morning INFO alert
  - 9:15am–3:15pm, every 5 min, Mon–Fri : agent cycle
  - 3:00pm daily      : squareoff all intraday positions
  - 3:30pm daily      : generate and send daily summary
  - 4:00pm daily      : post-market learning cycle

Startup / resume sequence (always runs before scheduler):
  1. Load bot_state.json checkpoint to detect what ran before a crash
  2. Run missed scheduled jobs (morning reset, learning) if the bot was down
  3. Reconcile fills that occurred while the bot was offline
  4. Ensure every open position has a live SL-M order
  5. Detect orphaned Kite positions with no journal record and create emergency records
  6. If restarting within market hours, fire an immediate agent cycle
"""

import json
import logging
import signal
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

from apscheduler.executors.pool import ThreadPoolExecutor as APSThreadPoolExecutor
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from dotenv import load_dotenv
load_dotenv()  # must run before any module-level code reads os.environ (e.g. Anthropic())

import config
import journal
import learning
import risk_manager
import market_data
import agent
import alerts
import telegram_agent
import weekly_backtest
import market_briefing
import market_scanner
from kite_client import KiteClient, KiteConnectionError

IST = ZoneInfo("Asia/Kolkata")

# ---------------------------------------------------------------------------
# Logging setup — IST timestamps, file + console handlers
# ---------------------------------------------------------------------------

class _ISTFormatter(logging.Formatter):
    def converter(self, timestamp):  # type: ignore[override]
        return datetime.fromtimestamp(timestamp, tz=IST).timetuple()

    def formatTime(self, record, datefmt=None):
        ct = datetime.fromtimestamp(record.created, tz=IST)
        if datefmt:
            return ct.strftime(datefmt)
        return ct.strftime("%Y-%m-%d %H:%M:%S IST")


class _JSONFormatter(logging.Formatter):
    """One JSON object per line — machine-readable structured log."""
    _ist_fmt = _ISTFormatter()

    def format(self, record: logging.LogRecord) -> str:
        entry: dict = {
            "time":   self._ist_fmt.formatTime(record),
            "level":  record.levelname,
            "logger": record.name,
            "msg":    record.getMessage(),
        }
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        # Pull any extra fields logged via extra={} kwarg
        for key, val in record.__dict__.items():
            if key not in logging.LogRecord.__dict__ and not key.startswith("_"):
                try:
                    json.dumps(val)   # only include JSON-serialisable extras
                    entry[key] = val
                except (TypeError, ValueError):
                    pass
        return json.dumps(entry, ensure_ascii=False)


def _setup_logging() -> None:
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    # Human-readable text log (DEBUG+) — rotated so it can't grow unbounded
    # (it had reached 180 MB before rotation was added)
    from logging.handlers import RotatingFileHandler
    fmt = _ISTFormatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    fh = RotatingFileHandler(
        config.LOG_FILE, maxBytes=20 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Structured JSON log (INFO+) — one JSON object per line for analysis
    json_log = config.LOG_FILE.replace(".log", ".json.log") if config.LOG_FILE.endswith(".log") \
        else config.LOG_FILE + ".json"
    jh = RotatingFileHandler(
        json_log, maxBytes=20 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    jh.setLevel(logging.INFO)
    jh.setFormatter(_JSONFormatter())

    # Console (INFO+)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    root.addHandler(fh)
    root.addHandler(jh)
    root.addHandler(ch)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------

_kite: KiteClient = None  # type: ignore[assignment]
_scheduler: BlockingScheduler = None  # type: ignore[assignment]
_profit_target_alerted: bool = False      # reset each morning; prevents repeat alerts
_traded_symbols_today: dict = {}          # symbol → entry count today
_unrealised_loss_alerted: set = set()     # kite_order_ids already warned; prevents per-cycle spam
_day_type: Optional[str] = None          # "trend" | "reversion" | "mixed" — set lazily at 9:30am


# ---------------------------------------------------------------------------
# State checkpoint — persisted across crashes so the bot can resume cleanly
# ---------------------------------------------------------------------------

_state_path = Path(config.BOT_STATE_FILE)


def _save_bot_state(**kwargs) -> None:
    """Merge kwargs into the on-disk state checkpoint (keyed by today's date).

    Writes are atomic: serialize to a temp file then rename. Prevents readers
    from observing a half-written JSON file (which previously caused
    `'str' object has no attribute 'get'` race-condition crashes).
    """
    try:
        existing: dict = {}
        if _state_path.exists():
            try:
                data = json.loads(_state_path.read_text())
                if isinstance(data, dict):
                    existing = data
            except Exception:
                pass
        existing.update(kwargs)
        existing["date"] = datetime.now(IST).date().isoformat()

        tmp_path = _state_path.with_suffix(_state_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(existing, indent=2))
        tmp_path.replace(_state_path)
    except Exception as exc:
        logger.warning("Could not save bot state: %s", exc)


_PID_LOCK_PATH = Path("bot.pid")


def _acquire_pid_lock() -> None:
    """
    Prevent multiple bot instances from running simultaneously. If another
    instance is detected (PID file exists and that process is alive), abort
    immediately with a clear error.

    Without this guard, multiple instances stomp each other's bot_state.json,
    journal writes, and Kite orders — the actual root cause of repeated
    `_save_bot_state` race crashes seen on 2026-06-11.
    """
    import os
    if _PID_LOCK_PATH.exists():
        try:
            existing_pid = int(_PID_LOCK_PATH.read_text().strip())
            # Check if that PID is still alive (signal 0 = test only)
            os.kill(existing_pid, 0)
            # If we get here, process is alive — abort
            logger.critical(
                "Another bot instance is already running (PID %d). "
                "Refusing to start a second one. Run `pkill -f main.py` to clear.",
                existing_pid,
            )
            sys.exit(1)
        except (ProcessLookupError, ValueError):
            # Stale lock from a previous crash — safe to remove
            logger.info("Removing stale PID lock (%s)", _PID_LOCK_PATH)
            _PID_LOCK_PATH.unlink(missing_ok=True)
        except PermissionError:
            # PID belongs to another user — be conservative, abort
            logger.critical("PID file owned by another process — aborting")
            sys.exit(1)

    _PID_LOCK_PATH.write_text(str(os.getpid()))
    logger.info("PID lock acquired: %d", os.getpid())


def _release_pid_lock() -> None:
    """Remove the PID file on clean shutdown."""
    try:
        _PID_LOCK_PATH.unlink(missing_ok=True)
    except Exception:
        pass


def _load_bot_state() -> dict:
    """Return the last persisted state dict, or {} if none exists."""
    try:
        if _state_path.exists():
            data = json.loads(_state_path.read_text())
            if isinstance(data, dict):
                return data
    except Exception as exc:
        logger.warning("Could not load bot state: %s", exc)
    return {}


# ---------------------------------------------------------------------------
# Runtime overrides — persistent config changes that survive restarts
# ---------------------------------------------------------------------------

def _load_runtime_overrides() -> dict:
    """
    Apply any parameter overrides saved by the Telegram agent to runtime_overrides.json.
    Called at startup and again at every morning reset (after AGENT_RISK_PARAMS is
    restored to defaults), so explicit owner overrides persist while Claude's
    in-session changes do not.
    Returns the dict of overrides actually applied (for alerting).
    """
    path = Path("runtime_overrides.json")
    applied: dict = {}
    if not path.exists():
        return applied
    try:
        overrides = json.loads(path.read_text())
        _RISK_KEYS = {
            "max_open_positions", "position_size_pct",
            "daily_loss_limit_pct", "per_trade_stop_loss_pct",
        }
        for param, value in overrides.items():
            if param in _RISK_KEYS:
                config.AGENT_RISK_PARAMS[param] = value
                applied[param] = value
                logger.info("Runtime override applied: %s = %s", param, value)
            elif param == "min_entry_confidence":
                config.MIN_ENTRY_CONFIDENCE = float(value)
                applied[param] = float(value)
                logger.info("Runtime override applied: min_entry_confidence = %s", value)
            elif param == "dry_run_capital":
                pass  # intentionally ignored — DRY_RUN_CAPITAL is set in config.py only
            # 'paused' is not applied at startup — bot always starts unpaused
    except Exception as exc:
        logger.warning("Failed to load runtime_overrides.json: %s", exc)
    return applied


# ---------------------------------------------------------------------------
# Recovery
# ---------------------------------------------------------------------------

def _run_recovery() -> None:
    """
    Full resume sequence on every startup:
      1. Detect missed jobs (morning reset, learning) and run them now
      2. Reconcile fills that occurred while the bot was offline
      3. Ensure every open position has a live SL-M order
      4. Detect orphaned Kite positions (no journal record) and create emergency records
    """
    logger.info("=== RECOVERY MODE START ===")

    state = _load_bot_state()
    today_str = datetime.now(IST).date().isoformat()
    now_ist = datetime.now(IST)
    is_same_day = state.get("date") == today_str

    # ------------------------------------------------------------------
    # 1. Morning reset — run if the bot was down at 9:10am
    # ------------------------------------------------------------------
    morning_reset_threshold = now_ist.replace(hour=9, minute=10, second=0, microsecond=0)
    if now_ist >= morning_reset_threshold and market_data.is_market_open_today():
        if not is_same_day or not state.get("morning_reset_done"):
            logger.info("Recovery: morning reset was missed — running now")
            try:
                risk_manager.reset_daily()
                _save_bot_state(morning_reset_done=True)
            except Exception as exc:
                logger.error("Recovery: morning reset failed: %s", exc)

    # ------------------------------------------------------------------
    # 1b. Repopulate in-memory same-day guards from journal (crash recovery)
    # ------------------------------------------------------------------
    global _traded_symbols_today, _unrealised_loss_alerted, _day_type
    # Restore today's day-type classification — without this, a mid-day restart
    # reclassifies with noon VIX/ADX instead of the opening data.
    if is_same_day and state.get("day_type") in ("trend", "reversion", "mixed"):
        _day_type = state["day_type"]
        logger.info("Recovery: restored day_type=%s from bot state", _day_type)
    today_trades = journal.get_trades_by_date()
    for t in today_trades:
        if t.get("action", "").lower() == "buy":
            sym = t["symbol"]
            _traded_symbols_today[sym] = _traded_symbols_today.get(sym, 0) + 1
    if _traded_symbols_today:
        logger.info("Repopulated traded_symbols_today from journal: %s", _traded_symbols_today)

    # ------------------------------------------------------------------
    # 2. Fetch live Kite state
    # ------------------------------------------------------------------
    try:
        portfolio = _kite.get_portfolio()
        orders = _kite.get_orders()
        positions = portfolio.get("net", [])
        open_positions = [p for p in positions if p.get("quantity", 0) != 0]
    except KiteConnectionError as exc:
        logger.critical("Recovery: cannot connect to Kite: %s", exc)
        alerts.send_alert(
            "Startup recovery failed",
            f"Kite MCP unreachable: {exc}",
            severity="CRITICAL",
        )
        return

    # ------------------------------------------------------------------
    # 3. Reconcile fills that happened while the bot was offline
    # ------------------------------------------------------------------
    logger.info("Recovery: reconciling fills since last cycle")
    _reconcile_sl_fills()

    # ------------------------------------------------------------------
    # 4. Ensure every open position has a live SL-M order
    # ------------------------------------------------------------------
    sl_symbols: set[str] = {
        order.get("tradingsymbol", "")
        for order in orders
        if order.get("order_type") in ("SL-M", "SL")
        and order.get("status") not in ("CANCELLED", "REJECTED", "COMPLETE")
    }

    missing_sl_count = 0
    for pos in open_positions:
        symbol = pos.get("tradingsymbol", "")
        qty = pos.get("quantity", 0)
        if symbol in sl_symbols:
            continue

        missing_sl_count += 1
        logger.warning("RECOVERY: missing SL for %s qty=%d — placing emergency SL", symbol, qty)
        try:
            quote = _kite.get_quote(symbol)
            ltp = float(
                quote.get(f"NSE:{symbol}", {}).get("last_price", 0)
                or pos.get("average_price", 0)
            )
            sl_price = ltp * (1 - config.EMERGENCY_SL_PRICE_PCT)
            sl_action = "SELL" if qty > 0 else "BUY"
            sl_order_id = _kite.place_sl_order(
                symbol=symbol,
                exchange=pos.get("exchange", "NSE"),
                action=sl_action,
                quantity=abs(qty),
                trigger_price=round(sl_price, 2),
            )
            logger.info("RECOVERY: emergency SL placed for %s → sl_order_id=%s", symbol, sl_order_id)
            for t in journal.get_open_trades():
                if t["symbol"] == symbol and not t.get("kite_sl_order_id"):
                    journal.update_sl_order_id(t["kite_order_id"], sl_order_id)
                    break
        except Exception as exc:
            logger.error("RECOVERY: failed to place SL for %s: %s", symbol, exc)

    # ------------------------------------------------------------------
    # 5. Detect orphaned Kite positions (position in Kite, nothing in journal)
    # ------------------------------------------------------------------
    open_journal_symbols = {t["symbol"] for t in journal.get_open_trades()}
    orphan_count = 0
    for pos in open_positions:
        symbol = pos.get("tradingsymbol", "")
        qty = int(pos.get("quantity", 0))
        if symbol in open_journal_symbols or qty <= 0:
            continue

        orphan_count += 1
        avg_price = float(pos.get("average_price") or 0)
        sl_price = round(avg_price * (1 - config.EMERGENCY_SL_PRICE_PCT), 2)
        logger.warning(
            "RECOVERY: orphaned position %s qty=%d avg=₹%.2f — creating emergency journal record",
            symbol, qty, avg_price,
        )
        journal.log_trade({
            "symbol": symbol,
            "action": "buy",
            "quantity": qty,
            "price": avg_price,
            "stop_loss": sl_price,
            "target": round(avg_price * 1.03, 2),
            "trade_type": "intraday",
            "reasoning": "Recovered on restart — no prior journal record found",
            "confidence": 0.0,
            "kite_order_id": f"recovered_{symbol}_{today_str}_{int(time.time())}",
            "kite_sl_order_id": "",
        })

    # ------------------------------------------------------------------
    # 6. Post-market learning — run if bot was down at 4pm
    # ------------------------------------------------------------------
    learning_threshold = now_ist.replace(hour=16, minute=0, second=0, microsecond=0)
    if now_ist >= learning_threshold and market_data.is_market_open_today():
        if not is_same_day or not state.get("learning_done"):
            logger.info("Recovery: post-market learning was missed — running now")
            # Mark as done BEFORE running so a second restart at exactly 4pm doesn't double-fire
            _save_bot_state(learning_done=True)
            try:
                lessons = learning.run_daily_learning()
                if lessons:
                    logger.info("Recovery: learning complete — %d rules for tomorrow",
                                len(lessons.get("rules_for_tomorrow", [])))
            except Exception as exc:
                logger.error("Recovery: learning run failed: %s", exc)

    summary = (
        f"{len(open_positions)} open position(s) | "
        f"{missing_sl_count} missing SL(s) fixed | "
        f"{orphan_count} orphaned position(s) recovered"
    )
    logger.info("=== RECOVERY MODE END: %s ===", summary)
    alerts.send_alert(
        "Bot restarted — recovery complete",
        summary,
        severity="WARNING" if (missing_sl_count > 0 or orphan_count > 0) else "INFO",
    )


def _maybe_schedule_immediate_cycle() -> None:
    """
    If restarting within market hours (9:30–14:59), register a one-shot agent cycle
    that fires as soon as the scheduler starts — avoids blocking startup.
    Skipped in swing mode: the swing cycle is once-daily, so a mid-session restart
    just waits for the scheduled run rather than forcing an extra scan (which could
    double-enter). Position management still happens at the next daily cycle.
    """
    if config.SWING_MODE:
        return
    now_ist = datetime.now(IST)
    if not market_data.is_market_open_today():
        return
    start = now_ist.replace(hour=9, minute=30, second=0, microsecond=0)
    end = now_ist.replace(hour=14, minute=59, second=0, microsecond=0)
    if start <= now_ist <= end:
        logger.info("Restart within market hours — scheduling immediate catch-up cycle")
        _scheduler.add_job(
            _job_agent_cycle,
            DateTrigger(run_date=datetime.now(IST)),
            id="immediate_catch_up",
            name="Immediate Catch-Up (restart recovery)",
        )


# ---------------------------------------------------------------------------
# Scheduled jobs
# ---------------------------------------------------------------------------

def _classify_day_type(india_vix: Optional[dict], regime: Optional[dict]) -> str:
    """
    Classify today as a trend or reversion day using three signals:
      - Overnight Nifty gap (previous close → today's open)
      - India VIX level
      - Opening ADX (from regime detection)

    2+ trend signals → "trend"  |  2+ reversion signals → "reversion"  |  else "mixed"
    Called once per day at the first agent cycle ≥ 9:30am.
    """
    # Overnight gap
    gap_pts = 0.0
    try:
        nifty_daily = market_data.fetch_candles("^NSEI", interval="1d", days=5)
        if nifty_daily is not None and len(nifty_daily) >= 2:
            prev_close = float(nifty_daily.iloc[-2]["Close"])
            current_nifty = market_data.get_ltp("^NSEI")
            if current_nifty > 0:
                gap_pts = abs(current_nifty - prev_close)
    except Exception as exc:
        logger.warning("Day classifier: gap computation failed: %s", exc)

    vix = india_vix.get("level") if india_vix else None
    adx = regime.get("adx") if regime else None

    trend_signals     = sum([
        gap_pts > config.DAY_TYPE_GAP_TREND_PTS,
        bool(vix and vix > config.DAY_TYPE_VIX_TREND),
        bool(adx and adx > config.DAY_TYPE_ADX_TREND),
    ])
    reversion_signals = sum([
        gap_pts < 40,
        bool(vix and vix < 16),
        bool(adx and adx < 20),
    ])

    if trend_signals >= 2:
        day_type = "trend"
    elif reversion_signals >= 2:
        day_type = "reversion"
    else:
        day_type = "mixed"

    logger.info(
        "Day classified: %s | gap=%.0fpts VIX=%s ADX=%s | trend=%d reversion=%d",
        day_type.upper(), gap_pts, vix, adx, trend_signals, reversion_signals,
    )
    return day_type


def _check_event_blackout(now_ist: datetime) -> tuple[bool, str]:
    """
    Check today's date against EVENT_CALENDAR_FILE.
    Returns (is_blocked, reason). For 'afternoon' duration, blocks only after
    EVENT_AFTERNOON_CUTOFF; for 'full_day', blocks entire session.
    Missing file or invalid JSON → no blackout (graceful degradation).
    """
    try:
        path = Path(config.EVENT_CALENDAR_FILE)
        if not path.exists():
            return False, ""
        data = json.loads(path.read_text())
        events = data.get("blackout_dates", [])
    except Exception as exc:
        logger.warning("Event calendar read failed (%s) — continuing without blackout", exc)
        return False, ""

    today = now_ist.date().isoformat()
    for ev in events:
        if ev.get("date") != today:
            continue
        duration = ev.get("duration", "full_day")
        reason   = ev.get("reason", "calendar event")
        if duration == "full_day":
            return True, f"{reason} (full-day)"
        if duration == "afternoon":
            cutoff_h, cutoff_m = map(int, config.EVENT_AFTERNOON_CUTOFF.split(":"))
            cutoff = now_ist.replace(hour=cutoff_h, minute=cutoff_m, second=0, microsecond=0)
            if now_ist >= cutoff:
                return True, f"{reason} (afternoon)"
    return False, ""


def _job_morning_reset() -> None:
    global _profit_target_alerted, _traded_symbols_today, _unrealised_loss_alerted, _day_type
    _profit_target_alerted = False
    _traded_symbols_today = {}
    _unrealised_loss_alerted = set()
    _day_type = None   # re-classified at first cycle ≥ 9:30am

    # Reset Claude's in-session risk param changes to defaults (the system prompt
    # promises "changes reset to defaults next morning"), then re-apply explicit
    # owner overrides from runtime_overrides.json so they remain visible, not silent.
    config.AGENT_RISK_PARAMS.update(config.DEFAULT_RISK_PARAMS)
    active_overrides = _load_runtime_overrides()
    if active_overrides:
        logger.warning("Owner overrides active after morning reset: %s", active_overrides)
        alerts.send_alert(
            "Risk overrides active",
            f"runtime_overrides.json is overriding defaults today: {active_overrides}\n"
            f"To return to defaults, delete runtime_overrides.json or ask the bot "
            f"to set the params back via Telegram.",
            severity="WARNING",
        )

    market_data.reset_candle_cache()   # force fresh full fetch on first cycle of the day
    try:
        _kite.load_instruments("NSE")  # refresh token cache for today's candle fetches
    except Exception as exc:
        logger.warning("Instrument token refresh failed at morning reset: %s", exc)
    logger.info("Morning reset triggered")
    if not market_data.is_market_open_today():
        nxt = market_data.next_trading_day()
        logger.info("Today is a market holiday — skipping reset. Next session: %s", nxt)
        return
    risk_manager.reset_daily()
    # Reset the daily state checkpoint for the new trading day
    _save_bot_state(morning_reset_done=True, learning_done=False, last_cycle_ist=None)
    try:
        try:
            portfolio = _kite.get_portfolio()
            capital = risk_manager.compute_current_capital(_kite)
        except KiteConnectionError:
            portfolio = {"net": [], "day": []}
            capital = config.DRY_RUN_CAPITAL if config.DRY_RUN else config.INITIAL_CAPITAL
        limits = risk_manager.compute_daily_limits(capital)
        positions = portfolio.get("net", [])
        open_count = len([p for p in positions if p.get("quantity", 0) != 0])
        dry    = " [DRY RUN]" if config.DRY_RUN else ""
        fo_tag = "  ⚠️ F&O EXPIRY — no new entries today" if market_data.is_fo_expiry_day() else ""
        alerts.send_alert(
            f"Market Open{dry} — Bot active",
            (
                f"Capital: ₹{capital:,.2f}\n"
                f"Max loss/day: ₹{limits['daily_loss_limit']:,.2f}  "
                f"Max/trade: ₹{limits['max_position_size']:,.2f}\n"
                f"Profit target: ₹{capital * config.DAILY_PROFIT_TARGET_PCT:,.2f}\n"
                f"Open positions: {open_count}"
                f"{fo_tag}"
            ),
            severity="INFO",
        )
    except Exception as exc:
        logger.error("Morning reset alert failed: %s", exc)


def _trade_charges(entry_price: float, exit_price: float, quantity: int) -> float:
    """Thin wrapper so callers don't import risk_manager directly for charges."""
    return risk_manager.compute_trade_charges(entry_price, exit_price, quantity)


def _pnl_str(gross: float, charges: float) -> str:
    """Format 'net ₹+X (gross ₹Y − chg ₹Z)' for alert messages."""
    net = gross - charges
    return f"₹{net:+.2f} net  (gross ₹{gross:+.2f} − chg ₹{charges:.2f})"


def _wait_for_fill(order_id: str, timeout: int = 15) -> Optional[float]:
    """
    Poll order status until COMPLETE or REJECTED/CANCELLED.
    Returns the average fill price on success, None on rejection or timeout.
    In DRY_RUN mode, simulates an instant fill at the current live LTP.
    """
    if config.DRY_RUN and order_id.startswith("DRYRUN_"):
        # Parse symbol from fake order_id: DRYRUN_BUY_RELIANCE_<ts> or DRYRUN_SLM_RELIANCE_<ts>
        parts = order_id.split("_")
        action = parts[1] if len(parts) >= 2 else ""
        symbol = parts[2] if len(parts) >= 3 else ""
        ltp = 0.0
        if symbol:
            try:
                quote = _kite.get_quote(symbol)
                ltp = float(quote.get(f"NSE:{symbol}", {}).get("last_price", 0) or 0)
            except Exception:
                ltp = 0.0
            if ltp <= 0:
                try:
                    ltp = market_data.get_ltp(symbol) or 0.0
                except Exception:
                    ltp = 0.0
            if ltp <= 0:
                # Last resort: most recent completed candle close.
                try:
                    df = market_data.fetch_candles(symbol, interval="5m", days=1)
                    if df is not None and not df.empty:
                        ltp = float(df["Close"].iloc[-1])
                except Exception:
                    ltp = 0.0

        # NEVER fabricate a fill price. The old `else 1.0` fallback booked a
        # catastrophic fake loss when the price couldn't be fetched (TATACOMM
        # 2026-06-16: a partial "sold @ ₹1.00" → -₹17,175 phantom loss that
        # poisoned realized P&L and the kill-criteria expectancy). If we truly
        # can't price the fill, abort it — callers treat None as "not filled".
        if ltp <= 0:
            logger.error(
                "[DRY RUN] Cannot determine fill price for %s — aborting fill "
                "(no live quote, no LTP, no candle). Order not booked.", order_id,
            )
            return None
        raw_fill = ltp

        # Apply adverse slippage — BUYs fill above LTP, SELLs and SLM fills below.
        if action == "SLM":
            slip = config.DRY_RUN_SLM_SLIPPAGE_BPS / 10000.0
            fill_price = round(raw_fill * (1 - slip), 2)   # SLM is a sell on stop
        elif action == "BUY":
            slip = config.DRY_RUN_SLIPPAGE_BPS / 10000.0
            fill_price = round(raw_fill * (1 + slip), 2)
        elif action == "SELL":
            slip = config.DRY_RUN_SLIPPAGE_BPS / 10000.0
            fill_price = round(raw_fill * (1 - slip), 2)
        else:
            fill_price = round(raw_fill, 2)

        logger.info(
            "[DRY RUN] Simulated fill for %s at ₹%.2f (LTP=%.2f, slip=%+.2f)",
            order_id, fill_price, raw_fill, fill_price - raw_fill,
        )
        return fill_price

    for _ in range(timeout):
        time.sleep(1)
        try:
            status = _kite.get_order_status(order_id)
            state = status.get("status", "")
            if state == "COMPLETE":
                price = float(status.get("average_price") or 0)
                logger.info("Order %s filled at ₹%.2f", order_id, price)
                return price if price > 0 else None
            if state in ("REJECTED", "CANCELLED"):
                logger.warning("Order %s was %s: %s", order_id, state,
                               status.get("status_message", ""))
                return None
        except Exception as exc:
            logger.warning("Fill check error for order %s: %s", order_id, exc)

    # Timeout — attempt cancellation to prevent a ghost fill with no journal record.
    logger.warning("Order %s fill not confirmed within %ds — attempting cancel", order_id, timeout)
    try:
        _kite.cancel_order(order_id)
        logger.info("Order %s cancelled after timeout", order_id)
    except Exception as exc:
        logger.warning("Could not cancel timed-out order %s: %s", order_id, exc)

    # ALWAYS do a final status check — the order may have filled (fully or
    # partially) in the race between our last poll and the cancel. A partial
    # fill that we silently drop leaves live shares with no journal record and
    # no stop loss until the next restart's recovery pass.
    try:
        status = _kite.get_order_status(order_id)
        state = status.get("status", "")
        if state == "COMPLETE":
            price = float(status.get("average_price") or 0)
            logger.warning("Order %s filled AFTER timeout at ₹%.2f — returning late fill", order_id, price)
            return price if price > 0 else None
        filled_qty = int(status.get("filled_quantity") or 0)
        if filled_qty > 0:
            sym = status.get("tradingsymbol", "?")
            avg = float(status.get("average_price") or 0)
            logger.critical(
                "Order %s PARTIALLY FILLED before cancel: %s x%d @ ₹%.2f — "
                "shares are live with NO journal record and NO stop loss",
                order_id, sym, filled_qty, avg,
            )
            alerts.send_alert(
                f"Partial fill orphaned: {sym}",
                f"Order {order_id} timed out and was cancelled, but {filled_qty} shares "
                f"filled at ₹{avg:.2f} first. They have NO stop loss and NO journal record. "
                f"Close or protect them manually NOW (restart recovery will also catch them).",
                severity="CRITICAL",
            )
    except Exception as exc:
        logger.warning("Final status check failed for order %s: %s", order_id, exc)
    return None


def _reconcile_sl_fills() -> None:
    """
    Detect exchange-triggered SL exits by comparing the journal against live positions.
    Runs at the start of every cycle to catch SL-M fires that happened between cycles.
    DRY_RUN trades are skipped here — their exits are handled by _check_dry_run_sl_triggers().
    """
    try:
        all_open = journal.get_open_trades()
        # Filter to real (non-DRY_RUN) trades only
        open_trades = [t for t in all_open if not (t.get("kite_order_id", "") or "").startswith("DRYRUN_")]
        if not open_trades:
            return

        portfolio = _kite.get_portfolio()
        live_positions = {
            p["tradingsymbol"]: p
            for p in portfolio.get("net", [])
            if p.get("quantity", 0) != 0
        }
        orders = _kite.get_orders()

        # Index completed SELL orders by symbol for fast lookup
        completed_sells: dict[str, dict] = {}
        for order in orders:
            if (
                order.get("status") == "COMPLETE"
                and order.get("transaction_type") == "SELL"
            ):
                sym = order.get("tradingsymbol", "")
                # Keep the most recent completed sell per symbol
                existing = completed_sells.get(sym)
                if not existing or order.get("order_timestamp", "") > existing.get("order_timestamp", ""):
                    completed_sells[sym] = order

        for trade in open_trades:
            symbol = trade["symbol"]
            if symbol in live_positions:
                continue  # Position still open — nothing to reconcile

            # Position is gone but journal still shows it open
            closing_order = completed_sells.get(symbol)
            if not closing_order:
                logger.warning(
                    "RECONCILE: %s position gone but no completed SELL found — manual close?",
                    symbol,
                )
                continue

            exit_price = float(closing_order.get("average_price") or 0)
            if exit_price <= 0:
                continue

            entry_price = float(trade.get("entry_price") or 0)
            qty = int(trade.get("quantity", 0))
            is_long = trade.get("action", "buy").lower() == "buy"
            gross_pnl = (exit_price - entry_price) * qty if is_long else (entry_price - exit_price) * qty
            charges   = _trade_charges(entry_price, exit_price, qty)
            net_pnl   = round(gross_pnl - charges, 2)

            journal.update_outcome(trade["kite_order_id"], exit_price, net_pnl,
                                   exit_reason="sl_or_external")
            risk_manager.record_trade_pnl(net_pnl)
            logger.info(
                "RECONCILE: %s closed at ₹%.2f | P&L %s (SL or external exit)",
                symbol, exit_price, _pnl_str(gross_pnl, charges),
            )
            today_pnl = risk_manager.get_today_pnl()
            alerts.send_alert(
                f"SL triggered: {symbol}",
                f"Exit ₹{exit_price:.2f} | P&L {_pnl_str(gross_pnl, charges)}",
                severity="WARNING",
                pnl_today=today_pnl.get("realized_pnl"),
            )
    except Exception as exc:
        logger.error("_reconcile_sl_fills failed: %s", exc)


def _build_ltp_cache() -> dict[str, float]:
    """
    Fetch LTPs for all open positions in a single batched Kite quote call.
    Called once per cycle and passed to all position-management functions,
    eliminating per-symbol round-trips to the MCP server.
    """
    open_trades = journal.get_open_trades()
    symbols = list({t["symbol"] for t in open_trades if t.get("symbol")})
    if not symbols:
        return {}
    cache = _kite.get_quotes(symbols)
    # Fall back to yfinance for any symbol the batch call missed
    for sym in symbols:
        if not cache.get(sym):
            cache[sym] = market_data.get_ltp(sym) or 0.0
    return cache


def _update_trailing_stops(ltp_cache: Optional[dict] = None) -> None:
    """
    For each open long position, trail the SL-M order up if price has moved favorably.
    Runs at the start of every cycle — lightweight, skips if no open trades.
    """
    open_trades = journal.get_open_trades()
    if not open_trades:
        return

    for trade in open_trades:
        symbol = trade["symbol"]
        entry_price = float(trade.get("entry_price") or 0)
        current_sl = float(trade.get("current_sl_price") or trade.get("stop_loss") or 0)
        kite_order_id = trade.get("kite_order_id", "")
        kite_sl_order_id = trade.get("kite_sl_order_id", "")
        qty = int(trade.get("quantity", 0))

        if entry_price <= 0 or current_sl <= 0 or qty <= 0:
            continue

        try:
            ltp = ltp_cache.get(symbol, 0) if ltp_cache else 0
            if ltp <= 0:
                try:
                    quote = _kite.get_quote(symbol)
                    ltp = float(quote.get(f"NSE:{symbol}", {}).get("last_price", 0) or 0)
                except Exception:
                    ltp = market_data.get_ltp(symbol)
            if ltp <= 0:
                continue

            # Only trail once trade has cleared +1R (one unit of initial risk).
            # Before +1R there's no profit cushion to protect — trailing here just
            # exits prematurely on normal pullbacks.
            initial_sl = float(trade.get("stop_loss") or 0)
            if initial_sl > 0 and entry_price > 0:
                risk_per_share = entry_price - initial_sl
                activation = entry_price + risk_per_share * config.TRAILING_SL_ACTIVATION_RR
            else:
                activation = entry_price * 1.005   # fallback if SL missing
            if ltp < activation:
                continue

            # ATR-based trail for mean reversion (tighter, scales with volatility).
            # Fixed % trail for ORB (wider — trend trades need room to breathe).
            trade_atr      = float(trade.get("atr") or 0)
            strategy       = trade.get("strategy_type", "mr")
            if strategy == "orb" or trade_atr <= 0:
                trail_dist = ltp * config.TRAILING_SL_PCT
            else:
                trail_dist = config.TRAILING_SL_ATR_MULT * trade_atr

            new_sl = round(ltp - trail_dist, 2)
            if new_sl <= current_sl:
                continue  # no improvement

            logger.info(
                "TRAILING SL: %s LTP=₹%.2f | %.2f → %.2f",
                symbol, ltp, current_sl, new_sl,
            )

            if kite_sl_order_id:
                try:
                    _kite.cancel_order(kite_sl_order_id)
                except Exception as exc:
                    logger.warning("Cancel old SL for %s failed: %s", symbol, exc)

            new_sl_order_id = _kite.place_sl_order(
                symbol=symbol,
                exchange=trade.get("exchange", "NSE"),
                action="SELL",
                quantity=qty,
                trigger_price=new_sl,
                trade_type=trade.get("trade_type", "intraday"),
            )
            journal.update_trailing_sl(kite_order_id, new_sl, new_sl_order_id)

        except Exception as exc:
            logger.error("Trailing SL update failed for %s: %s", symbol, exc)


def _get_dry_run_open_positions(ltp_cache: Optional[dict] = None) -> list[dict]:
    """
    Build a live-enriched position list from DRY_RUN journal trades.
    Fetches current LTP for each position so Claude gets real unrealised P&L.
    Returns in the same format as Kite portfolio["net"] entries.
    """
    open_trades = journal.get_open_trades()
    positions = []
    for trade in open_trades:
        if not (trade.get("kite_order_id", "") or "").startswith("DRYRUN_"):
            continue
        symbol = trade["symbol"]
        entry_price = float(trade.get("entry_price") or 0)
        qty = int(trade.get("quantity", 0))
        if qty <= 0 or entry_price <= 0:
            continue
        ltp = ltp_cache.get(symbol, 0) if ltp_cache else 0
        if ltp <= 0:
            try:
                quote = _kite.get_quote(symbol)
                ltp = float(quote.get(f"NSE:{symbol}", {}).get("last_price", 0) or 0)
            except Exception:
                ltp = market_data.get_ltp(symbol) or 0
        ltp = ltp or entry_price
        positions.append({
            "tradingsymbol": symbol,
            "exchange": trade.get("exchange", "NSE"),
            "quantity": qty,
            "average_price": entry_price,
            "last_price": ltp,
            "pnl": round((ltp - entry_price) * qty, 2),
            "product": "MIS",
        })
    return positions


def _dip_below_sl_since_entry(symbol: str, stop_loss: float, entry_ts_str: str) -> bool:
    """
    DRY_RUN realism helper: did any COMPLETED 5m candle since entry trade below
    the stop? Catches intra-cycle dips that recovered before the LTP check —
    live, the exchange SL-M would have fired on that dip.
    Returns False on any data problem (falls back to LTP-only behaviour).
    """
    try:
        entry_ts = datetime.fromisoformat(entry_ts_str)
        if entry_ts.tzinfo is None:
            entry_ts = entry_ts.replace(tzinfo=IST)
        df = market_data.fetch_candles(symbol, interval="5m", days=1)
        if df is None or len(df) < 2:
            return False
        if getattr(df.index, "tz", None) is None:
            df = df.tz_localize(IST)
        # Drop the last row (current, still-forming candle) and anything pre-entry
        completed = df.iloc[:-1]
        since_entry = completed[completed.index > entry_ts]
        if since_entry.empty:
            return False
        return float(since_entry["Low"].min()) <= stop_loss
    except Exception as exc:
        logger.debug("Candle-low SL check failed for %s: %s", symbol, exc)
        return False


def _check_dry_run_sl_triggers(today_pnl: dict, ltp_cache: Optional[dict] = None) -> None:
    """
    DRY_RUN only: simulate SL exits for each open trade. Called once per cycle
    in place of _reconcile_sl_fills().

    Realism rules (keep paper P&L honest — it decides go/no-go for live):
      - Trigger on LTP ≤ SL, OR on any completed 5m candle low ≤ SL since entry
        (a dip that recovered would still have fired the exchange SL-M).
      - Fill at min(LTP, SL) — a gap through the stop fills at the gapped price,
        not at the trigger.
      - Apply DRY_RUN_SLM_SLIPPAGE_BPS adverse slippage on the fill.
    """
    slm_slip = config.DRY_RUN_SLM_SLIPPAGE_BPS / 10000.0
    open_trades = journal.get_open_trades()
    for trade in open_trades:
        if not (trade.get("kite_order_id", "") or "").startswith("DRYRUN_"):
            continue
        symbol = trade["symbol"]
        stop_loss = float(trade.get("current_sl_price") or trade.get("stop_loss") or 0)
        entry_price = float(trade.get("entry_price") or 0)
        qty = int(trade.get("quantity", 0))
        kite_order_id = trade.get("kite_order_id", "")
        if stop_loss <= 0 or qty <= 0 or entry_price <= 0:
            continue
        try:
            ltp = ltp_cache.get(symbol, 0) if ltp_cache else 0
            if ltp <= 0:
                try:
                    quote = _kite.get_quote(symbol)
                    ltp = float(quote.get(f"NSE:{symbol}", {}).get("last_price", 0) or 0)
                except Exception:
                    ltp = market_data.get_ltp(symbol)
            if ltp <= 0:
                continue

            if ltp <= stop_loss:
                # Currently at/below stop — fill at the worse of LTP (gap) and SL
                fill_basis = min(ltp, stop_loss)
                trigger_note = f"LTP ₹{ltp:.2f} ≤ SL ₹{stop_loss:.2f}"
            elif _dip_below_sl_since_entry(symbol, stop_loss, trade.get("timestamp", "")):
                # Dipped through the stop intra-cycle and recovered — live SL-M
                # would have filled at ~trigger when the dip happened
                fill_basis = stop_loss
                trigger_note = f"intra-cycle dip ≤ SL ₹{stop_loss:.2f} (LTP now ₹{ltp:.2f})"
            else:
                continue

            fill_price = round(fill_basis * (1 - slm_slip), 2)
            gross_pnl = (fill_price - entry_price) * qty
            charges   = _trade_charges(entry_price, fill_price, qty)
            net_pnl   = round(gross_pnl - charges, 2)
            journal.update_outcome(kite_order_id, fill_price, net_pnl, exit_reason="sl_hit")
            risk_manager.record_trade_pnl(net_pnl)
            logger.info(
                "[DRY RUN] SL triggered: %s | %s | fill ₹%.2f (slip %.0fbps) | P&L %s",
                symbol, trigger_note, fill_price,
                config.DRY_RUN_SLM_SLIPPAGE_BPS, _pnl_str(gross_pnl, charges),
            )
            alerts.send_alert(
                f"[DRY RUN] SL triggered: {symbol}",
                f"{trigger_note} | fill ₹{fill_price:.2f} | P&L {_pnl_str(gross_pnl, charges)}",
                severity="WARNING",
                pnl_today=today_pnl.get("realized_pnl"),
            )
        except Exception as exc:
            logger.warning("[DRY RUN] SL check failed for %s: %s", symbol, exc)


def _check_partial_profit(ltp_cache: Optional[dict] = None) -> None:
    """
    Book 50% of a position when unrealised gain reaches 1× initial risk.
    Move the remaining SL to breakeven so the trade can't become a loss.
    Only fires once per trade (partial_booked flag).

    DISABLED by default (config.ENABLE_PARTIAL_BOOKING): the partial + breakeven
    move was scratching every winner's runner (2026-06-17 MFE analysis). The
    strategy now takes the full position off at the +1.2R target instead.
    """
    if not config.ENABLE_PARTIAL_BOOKING:
        return
    open_trades = journal.get_open_trades()
    if not open_trades:
        return

    for trade in open_trades:
        if trade.get("partial_booked", 0):
            continue

        symbol = trade["symbol"]
        entry_price = float(trade.get("entry_price") or 0)
        stop_loss = float(trade.get("stop_loss") or 0)
        qty = int(trade.get("quantity", 0))
        kite_order_id = trade.get("kite_order_id", "")
        kite_sl_order_id = trade.get("kite_sl_order_id", "")

        if entry_price <= 0 or stop_loss <= 0 or qty < 2:
            continue

        risk_per_share = entry_price - stop_loss
        if risk_per_share <= 0:
            continue

        partial_target = entry_price + risk_per_share * config.PARTIAL_PROFIT_RR

        try:
            ltp = ltp_cache.get(symbol, 0) if ltp_cache else 0
            if ltp <= 0:
                try:
                    quote = _kite.get_quote(symbol)
                    ltp = float(quote.get(f"NSE:{symbol}", {}).get("last_price", 0) or 0)
                except Exception:
                    ltp = market_data.get_ltp(symbol)
            if ltp < partial_target:
                continue

            sell_qty = qty // 2
            if sell_qty <= 0:
                continue

            logger.info(
                "PARTIAL PROFIT: %s LTP=₹%.2f target=₹%.2f — selling %d/%d",
                symbol, ltp, partial_target, sell_qty, qty,
            )

            order_id = _kite.place_order(
                symbol=symbol,
                exchange=trade.get("exchange", "NSE"),
                action="SELL",
                quantity=sell_qty,
                order_type="MARKET",
                price=None,
                trade_type=trade.get("trade_type", "intraday"),
            )
            fill_price = _wait_for_fill(order_id)
            if fill_price is None:
                logger.warning("Partial profit order for %s not filled", symbol)
                continue

            gross_partial  = (fill_price - entry_price) * sell_qty
            charges_partial = _trade_charges(entry_price, fill_price, sell_qty)
            net_partial    = round(gross_partial - charges_partial, 2)
            remaining_qty  = qty - sell_qty

            # Mark as partially booked IMMEDIATELY after the sell fills — before attempting
            # the breakeven SL. This prevents a double-sell if the SL placement below fails
            # and the next cycle re-enters this code path seeing partial_booked=0.
            journal.mark_partial_booked(kite_order_id, remaining_qty, net_partial)
            risk_manager.record_trade_pnl(net_partial)

            # Cancel old SL, place new breakeven SL on remaining shares
            if kite_sl_order_id:
                try:
                    _kite.cancel_order(kite_sl_order_id)
                except Exception:
                    pass

            be_sl = round(entry_price, 2)  # true breakeven — 0.1% was too tight, triggered on normal noise
            new_sl_order_id = ""
            try:
                new_sl_order_id = _kite.place_sl_order(
                    symbol=symbol,
                    exchange=trade.get("exchange", "NSE"),
                    action="SELL",
                    quantity=remaining_qty,
                    trigger_price=be_sl,
                    trade_type=trade.get("trade_type", "intraday"),
                )
            except Exception as exc:
                logger.critical(
                    "Breakeven SL FAILED for %s after partial sell — position unprotected: %s",
                    symbol, exc,
                )
                current_pnl = risk_manager.get_today_pnl()
                alerts.send_alert(
                    f"Breakeven SL failed: {symbol}",
                    f"Sold {sell_qty} shares, partial P&L recorded, but breakeven SL failed. "
                    f"Manual SL required for remaining {remaining_qty} shares.",
                    severity="CRITICAL",
                    pnl_today=current_pnl.get("realized_pnl"),
                )
                continue  # partial_booked is already set — no double-sell risk

            journal.update_trailing_sl(kite_order_id, be_sl, new_sl_order_id)
            today_pnl = risk_manager.get_today_pnl()
            alerts.send_alert(
                f"Partial profit: {symbol}",
                (
                    f"Sold {sell_qty} @ ₹{fill_price:.2f} | "
                    f"P&L {_pnl_str(gross_partial, charges_partial)} | "
                    f"SL → breakeven ₹{be_sl:.2f} | {remaining_qty} shares remaining"
                ),
                severity="INFO",
                pnl_today=today_pnl.get("realized_pnl"),
            )

        except Exception as exc:
            logger.error("Partial profit check failed for %s: %s", symbol, exc)


def _mechanical_sell(trade: dict, ltp: float, reason: str, today_pnl: dict) -> None:
    """
    Execute a rule-triggered exit for an open trade.
    Cancels the standing SL-M order, places a market SELL, journals the outcome.
    """
    symbol        = trade["symbol"]
    qty           = int(trade.get("quantity") or 0)
    exchange      = trade.get("exchange", "NSE")
    trade_type    = trade.get("trade_type", "intraday")
    kite_order_id = trade.get("kite_order_id", "")
    kite_sl_id    = trade.get("kite_sl_order_id", "")
    entry_price   = float(trade.get("entry_price") or 0)

    try:
        # Cancel standing SL-M first so it doesn't race with our market sell
        if kite_sl_id:
            try:
                _kite.cancel_order(kite_sl_id)
            except Exception as exc:
                logger.warning("Could not cancel SL order for %s: %s", symbol, exc)

        order_id = _kite.place_order(
            symbol=symbol, exchange=exchange, action="SELL",
            quantity=qty, order_type="MARKET", price=None, trade_type=trade_type,
        )
        fill_price = _wait_for_fill(order_id)
        if fill_price is None:
            logger.error("Mechanical sell for %s did not fill — position still open", symbol)
            alerts.send_alert(
                f"Mechanical exit FAILED — journal stuck open: {symbol}",
                f"Reason: {reason}\nOrder {order_id} did not fill. "
                f"Journal still shows trade as open. Manual intervention required.",
                severity="CRITICAL",
                pnl_today=today_pnl.get("realized_pnl"),
            )
            return

        gross_pnl = (fill_price - entry_price) * qty
        charges   = _trade_charges(entry_price, fill_price, qty)
        net_pnl   = round(gross_pnl - charges, 2)
        # "Target hit: ..." → "target_hit" etc. — stable keys for exit-autopsy analysis
        reason_key = reason.split(":")[0].strip().lower().replace(" ", "_")
        journal.update_outcome(kite_order_id, fill_price, net_pnl, exit_reason=reason_key)
        risk_manager.record_trade_pnl(net_pnl)

        updated_pnl = risk_manager.get_today_pnl()
        tag = reason.split(":")[0]   # e.g. "Target hit" or "Time stop"
        alerts.send_alert(
            f"Exit [{tag}]: {symbol}",
            f"{reason}\nExit ₹{fill_price:.2f} | P&L {_pnl_str(gross_pnl, charges)}",
            severity="INFO",
            pnl_today=updated_pnl.get("realized_pnl"),
        )
        logger.info("Mechanical exit %s | fill ₹%.2f | P&L %s | %s",
                    symbol, fill_price, _pnl_str(gross_pnl, charges), reason)

    except Exception as exc:
        logger.error("Mechanical sell failed for %s: %s", symbol, exc)
        alerts.send_alert(
            f"Mechanical exit FAILED: {symbol}",
            f"Reason: {reason}\nError: {exc}\nPosition may still be open — check manually.",
            severity="CRITICAL",
            pnl_today=today_pnl.get("realized_pnl"),
        )


def _check_mechanical_exits(
    today_pnl: dict,
    india_vix: Optional[dict],
    sector_perf: Optional[dict],
    ltp_cache: Optional[dict] = None,
) -> None:
    """
    Replaces the Claude hold/exit loop with four deterministic rules.
    Called once per cycle BEFORE the entry scan.

    Rule 1 — Target hit:      LTP >= scanner's target price → sell
    Rule 2 — Time stop:       position flat (±0.3%) after 60 min → sell dead money
    Rule 3 — Sector collapse: sector down >2.5% today AND trade underwater → sell
    Rule 4 — VIX spike:       VIX > 22 → move all SLs to breakeven (no forced exit)

    Also fires the unrealised loss warning (was previously in the Claude loop).
    """
    open_trades = journal.get_open_trades()
    if not open_trades:
        return

    vix_level   = india_vix.get("level") if india_vix else None
    vix_spiked  = vix_level is not None and vix_level > 22
    now_ist     = datetime.now(IST)

    for trade in open_trades:
        symbol        = trade["symbol"]
        entry_price   = float(trade.get("entry_price") or 0)
        qty           = int(trade.get("quantity") or 0)
        target        = float(trade.get("target") or 0)
        kite_order_id = trade.get("kite_order_id", "")
        timestamp_str = trade.get("timestamp", "")

        if qty <= 0 or entry_price <= 0:
            continue

        # Fetch LTP (use cycle cache if available, fall back to individual call)
        ltp = ltp_cache.get(symbol, 0) if ltp_cache else 0
        if ltp <= 0:
            try:
                quote = _kite.get_quote(symbol)
                ltp = float(quote.get(f"NSE:{symbol}", {}).get("last_price", 0) or 0)
            except Exception:
                ltp = market_data.get_ltp(symbol)
        if ltp <= 0:
            continue

        unrealised_pct = (ltp - entry_price) / entry_price

        # Unrealised loss warning (>1.5%) — fires once per trade, not every cycle
        if unrealised_pct < -0.015 and kite_order_id not in _unrealised_loss_alerted:
            _unrealised_loss_alerted.add(kite_order_id)
            position_value = qty * entry_price
            alerts.send_alert(
                "Unrealised loss warning",
                f"{symbol}: unrealised P&L ₹{unrealised_pct*position_value:+.2f} "
                f"({unrealised_pct*100:.1f}%)",
                severity="WARNING",
                pnl_today=today_pnl.get("realized_pnl"),
            )

        exit_reason: Optional[str] = None

        # --- Rule 1: Target hit ---
        # Skip if partial profit already booked — position is now de-risked (SL at breakeven)
        # and the remaining half should be held by trailing SL, not force-exited here.
        if target > 0 and ltp >= target and not trade.get("partial_booked", 0):
            exit_reason = f"Target hit: LTP ₹{ltp:.2f} ≥ target ₹{target:.2f}"

        # --- Rule 2: Time stop — flat after TIME_STOP_MINUTES ---
        if not exit_reason and timestamp_str:
            try:
                entry_dt = datetime.fromisoformat(timestamp_str)
                if entry_dt.tzinfo is None:
                    entry_dt = entry_dt.replace(tzinfo=IST)
                minutes_held = (now_ist - entry_dt).total_seconds() / 60
                if (minutes_held >= config.TIME_STOP_MINUTES
                        and abs(unrealised_pct) < config.TIME_STOP_FLAT_THRESHOLD):
                    exit_reason = (
                        f"Time stop: {minutes_held:.0f} min held, "
                        f"flat at {unrealised_pct*100:+.2f}%"
                    )
            except Exception as exc:
                logger.warning("Time stop calc failed for %s: %s", symbol, exc)

        # --- Rule 3: Sector collapse — sector down >2.5% AND trade underwater ---
        if not exit_reason and sector_perf and unrealised_pct < 0:
            sector   = config.SECTOR_MAP.get(symbol)
            perf_key = config.SECTOR_TO_PERF_KEY.get(sector, "") if sector else ""
            if perf_key:
                s_data = sector_perf.get(perf_key, {})
                chg    = s_data.get("change_pct", 0)
                if chg < -(config.SECTOR_COLLAPSE_PCT * 100):
                    exit_reason = (
                        f"Sector collapse: {perf_key} down {chg:.1f}% today "
                        f"and trade is {unrealised_pct*100:.1f}% underwater"
                    )

        if exit_reason:
            _mechanical_sell(trade, ltp, exit_reason, today_pnl)
            # Refresh P&L after exit so next iteration has accurate state
            today_pnl = risk_manager.get_today_pnl()
            continue

        # --- Rule 4: VIX spike → move SL to breakeven (protect without exiting) ---
        if vix_spiked and unrealised_pct > 0.001:   # only move to BE if we're in profit
            current_sl  = float(trade.get("current_sl_price") or trade.get("stop_loss") or 0)
            breakeven_sl = round(entry_price * 1.001, 2)
            if current_sl < breakeven_sl:
                kite_sl_id = trade.get("kite_sl_order_id", "")
                try:
                    if kite_sl_id:
                        _kite.cancel_order(kite_sl_id)
                    new_sl_id = _kite.place_sl_order(
                        symbol=symbol,
                        exchange=trade.get("exchange", "NSE"),
                        action="SELL", quantity=qty,
                        trigger_price=breakeven_sl,
                        trade_type=trade.get("trade_type", "intraday"),
                    )
                    journal.update_trailing_sl(kite_order_id, breakeven_sl, new_sl_id)
                    logger.info(
                        "VIX spike (%.1f): %s SL moved to breakeven ₹%.2f",
                        vix_level, symbol, breakeven_sl,
                    )
                except Exception as exc:
                    logger.warning("VIX breakeven SL failed for %s: %s", symbol, exc)


def _compute_dynamic_profit_target(
    capital: float,
    india_vix: Optional[dict],
) -> float:
    """
    Compute today's profit target dynamically from live session context.

    Base = DAILY_PROFIT_TARGET_PCT (3%). Adjustments (in percentage points):
      Win rate ≥ 70% (≥5 trades)  → +2.0%    Win rate < 40%   → -1.0%
      Win rate ≥ 60% (≥5 trades)  → +1.0%    Win rate < 50%   → -0.5%
      3+ consecutive losses        → -1.5%    2 consec. losses → -0.5%
      VIX < 14                     → +0.5%    VIX 18–20        → -0.5%
      VIX ≥ 20                     → -1.0%
      After 1:30pm                 → -0.5%    After noon       → -0.25%
    Clamped to [1.5%, 6%] of capital.
    """
    # DRY_RUN guard — never use INITIAL_CAPITAL (₹1L fallback) in paper mode
    if config.DRY_RUN and capital < config.DRY_RUN_CAPITAL * 0.5:
        logger.warning(
            "Dynamic target: capital ₹%.0f looks wrong in DRY_RUN — forcing DRY_RUN_CAPITAL ₹%.0f",
            capital, config.DRY_RUN_CAPITAL,
        )
        capital = config.DRY_RUN_CAPITAL

    base_pct = config.DAILY_PROFIT_TARGET_PCT
    adjustment = 0.0
    factors: list[str] = []

    # Win rate today (require ≥5 completed trades — small samples are noise)
    summary = journal.get_daily_summary()
    total = summary.get("total", 0)
    wins  = summary.get("wins", 0)
    if total >= 5:
        win_rate = wins / total
        if win_rate >= 0.70:
            adjustment += 0.020
            factors.append(f"win_rate={win_rate:.0%} → +2.0%")
        elif win_rate >= 0.60:
            adjustment += 0.010
            factors.append(f"win_rate={win_rate:.0%} → +1.0%")
        elif win_rate < 0.40:
            adjustment -= 0.010
            factors.append(f"win_rate={win_rate:.0%} → -1.0%")
        elif win_rate < 0.50:
            adjustment -= 0.005
            factors.append(f"win_rate={win_rate:.0%} → -0.5%")

    # Consecutive loss streak — today's trades only (no carryover from yesterday)
    today_trades = journal.get_trades_by_date()
    closed = [t for t in reversed(today_trades) if t.get("outcome_pnl") is not None]
    streak = 0
    for t in closed:
        total_pnl = (t.get("outcome_pnl") or 0) + (t.get("partial_pnl") or 0)
        if total_pnl < 0:
            streak += 1
        else:
            break
    if streak >= 4:
        adjustment -= 0.015
        factors.append(f"streak={streak} losses → -1.5%")
    elif streak == 3:
        adjustment -= 0.010
        factors.append(f"streak={streak} losses → -1.0%")
    elif streak == 2:
        adjustment -= 0.005
        factors.append(f"streak={streak} losses → -0.5%")

    # India VIX
    vix_level = india_vix.get("level") if india_vix else None
    if vix_level is not None:
        if vix_level < 14:
            adjustment += 0.005
            factors.append(f"VIX={vix_level:.1f} → +0.5%")
        elif vix_level >= 20:
            adjustment -= 0.010
            factors.append(f"VIX={vix_level:.1f} → -1.0%")
        elif vix_level >= 18:
            adjustment -= 0.005
            factors.append(f"VIX={vix_level:.1f} → -0.5%")

    # Time of day
    now_ist = datetime.now(IST)
    time_decimal = now_ist.hour + now_ist.minute / 60
    if time_decimal >= 13.5:
        adjustment -= 0.005
        factors.append("after 1:30pm → -0.5%")
    elif time_decimal >= 12.0:
        adjustment -= 0.0025
        factors.append("after noon → -0.25%")

    target_pct = max(0.015, min(0.06, base_pct + adjustment))
    target_amt = capital * target_pct

    logger.info(
        "Dynamic profit target: %.1f%% (₹%.2f) | base=%.1f%% adj=%+.2f%% | %s",
        target_pct * 100, target_amt, base_pct * 100, adjustment * 100,
        " | ".join(factors) if factors else "no adjustments",
    )
    return target_amt


def _job_agent_cycle() -> None:
    """
    Main agent cycle — runs every 5 min during market hours.
    New entry scans are cut off at 1:30pm to avoid choppy midday price action.
    Open positions are managed by mechanical rules until 14:59.
    """
    now_ist = datetime.now(IST)

    # Check market holiday first (covers weekends + all NSE holidays)
    if not market_data.is_market_open_today():
        logger.info("Market holiday today — skipping cycle")
        return

    market_open = now_ist.replace(hour=9, minute=15, second=0, microsecond=0)
    # Stop at 14:59 so the 15:00 squareoff job never races with an active cycle
    market_close = now_ist.replace(hour=14, minute=59, second=0, microsecond=0)
    if not (market_open <= now_ist <= market_close):
        logger.debug("Outside market hours (%s) — skipping cycle", now_ist.strftime("%H:%M"))
        return

    # Skip 9:15–9:30 opening — wide spreads, fake breakouts, thin orderbook
    open_noise_end = now_ist.replace(hour=9, minute=30, second=0, microsecond=0)
    if now_ist < open_noise_end:
        logger.info("Skipping volatile open period (9:15–9:30)")
        return

    # New entries allowed until 1:30pm only.
    # Intraday backtest (5729 setups, 97 symbols, 60 days) showed:
    #   morning 9-11am:   48.1% win, +0.04% avg  ← best window
    #   midday 11am-1pm:  45.9% win, -0.05% avg  ← borderline
    #   afternoon 1-3pm:  41.5% win, -0.12% avg  ← net loss after brokerage, no edge
    entry_cutoff = now_ist.replace(hour=13, minute=30, second=0, microsecond=0)
    new_entries_allowed = now_ist <= entry_cutoff

    # Lunch dead-zone — NSE liquidity collapses 11:30-12:45 IST every day.
    # Mean-reversion bounces fail without volume; 18% WR in this window historically.
    lunch_start_h, lunch_start_m = map(int, config.LUNCH_BLACKOUT_START.split(":"))
    lunch_end_h,   lunch_end_m   = map(int, config.LUNCH_BLACKOUT_END.split(":"))
    lunch_start = now_ist.replace(hour=lunch_start_h, minute=lunch_start_m, second=0, microsecond=0)
    lunch_end   = now_ist.replace(hour=lunch_end_h,   minute=lunch_end_m,   second=0, microsecond=0)
    if lunch_start <= now_ist < lunch_end:
        logger.info(
            "Lunch blackout (%s–%s IST) — no new entries this cycle",
            config.LUNCH_BLACKOUT_START, config.LUNCH_BLACKOUT_END,
        )
        new_entries_allowed = False

    # Event calendar blackout — RBI/Fed/expiry/earnings days.
    event_blackout, event_reason = _check_event_blackout(now_ist)
    if event_blackout:
        logger.info("Event blackout: %s — no new entries", event_reason)
        new_entries_allowed = False

    # Thursday expiry blackout — gamma rebalancing whipsaws mean reversion.
    # weekday(): Mon=0 … Thu=3
    if now_ist.weekday() == 3:
        thu_h, thu_m = map(int, config.THURSDAY_EXPIRY_CUTOFF.split(":"))
        thu_cutoff = now_ist.replace(hour=thu_h, minute=thu_m, second=0, microsecond=0)
        if now_ist >= thu_cutoff:
            logger.info(
                "Thursday expiry blackout — no new entries after %s IST",
                config.THURSDAY_EXPIRY_CUTOFF,
            )
            new_entries_allowed = False

    # Respect Telegram PAUSE command
    if alerts.is_paused():
        logger.info("Bot is PAUSED via Telegram command — skipping cycle (send /resume to continue)")
        return

    logger.info("Agent cycle start: %s", now_ist.strftime("%H:%M IST"))
    _save_bot_state(last_cycle_ist=now_ist.isoformat())

    # Detect any SL-M triggers that fired since the last cycle
    _reconcile_sl_fills()

    # Batch-fetch LTPs for all open positions once — reused by trailing stops,
    # partial profit, SL simulation, and mechanical exits to avoid per-symbol calls.
    ltp_cache = _build_ltp_cache()

    # Track max favorable/adverse excursion per open trade — the data that
    # answers "did time-stopped trades bounce after we left" at day's end.
    try:
        journal.update_excursions(ltp_cache)
    except Exception as exc:
        logger.warning("Excursion update failed: %s", exc)

    # Partial profit FIRST (locks gain + moves SL to breakeven), then trailing
    # (tries to push SL above breakeven on the runner half). Reverse order would
    # let trailing's new SL be overwritten by partial's breakeven move.
    _check_partial_profit(ltp_cache)
    _update_trailing_stops(ltp_cache)

    # Flush any pending alert retries
    alerts.flush_retry_queue()

    try:
        # 1. Fetch portfolio state and macro context.
        #    In DRY_RUN, a Kite MCP outage is non-fatal: portfolio is synthesised from the
        #    journal, capital falls back to INITIAL_CAPITAL, and quotes use yfinance LTP.
        try:
            portfolio = _kite.get_portfolio()
            capital = risk_manager.compute_current_capital(_kite)
        except KiteConnectionError as exc:
            if not config.DRY_RUN:
                raise  # live mode: surface the error as before
            logger.warning("Kite MCP unavailable (DRY_RUN) — using journal portfolio + DRY_RUN_CAPITAL: %s", exc)
            portfolio = {"net": [], "day": []}
            capital = config.DRY_RUN_CAPITAL
        limits = risk_manager.compute_daily_limits(capital)

        nifty_trend = market_data.get_nifty_trend()
        india_vix = market_data.get_india_vix()
        sector_perf = market_data.get_sector_performance()
        regime = market_data.get_market_regime()
        today_pnl = risk_manager.get_today_pnl()
        recent_trades = journal.get_recent_trades(5)

        # 2. In DRY_RUN: simulate SL triggers against live prices before evaluating positions
        if config.DRY_RUN:
            _check_dry_run_sl_triggers(today_pnl, ltp_cache)
            today_pnl = risk_manager.get_today_pnl()  # refresh after any simulated exits

        # 3. Check daily loss limit
        if not risk_manager.check_limits(capital):
            logger.warning("Daily loss limit hit — halting trading, closing all positions")
            alerts.send_alert(
                "Daily loss limit hit",
                f"Realized P&L: ₹{today_pnl.get('realized_pnl', 0):+.2f} — all positions will be closed",
                severity="CRITICAL",
                pnl_today=today_pnl.get("realized_pnl"),
            )
            if config.DRY_RUN:
                _dry_run_squareoff_all(reason="loss_limit_squareoff")
            else:
                risk_manager.auto_squareoff_all(_kite)
            return

        # 4. Gate: F&O expiry day — no new entries, options pinning makes signals unreliable
        if market_data.is_fo_expiry_day():
            logger.info("F&O expiry day — blocking new entries, managing open positions only")
            new_entries_allowed = False

        # 4b. Gate: VIX ≥ VIX_ENTRY_BLOCK_LEVEL — high fear, hard block regardless of Claude's view
        vix_level_now = india_vix.get("level") if india_vix else None
        if vix_level_now is not None and vix_level_now >= config.VIX_ENTRY_BLOCK_LEVEL:
            logger.info(
                "VIX %.1f >= %.1f — high-fear regime, blocking new entries",
                vix_level_now, config.VIX_ENTRY_BLOCK_LEVEL,
            )
            new_entries_allowed = False

        # 4c. Gate: market regime — block new longs in trending_down market
        #     Mean reversion fails when the market is in a sustained downtrend.
        if not regime.get("entry_allowed", True):
            logger.info("Regime gate: %s — %s", regime.get("regime", "").upper(), regime.get("reason", ""))
            new_entries_allowed = False

        # 4d. Gate: consecutive-loss circuit breaker — 3 losses in a row → 30-min cooldown
        if new_entries_allowed:
            today_closed = [t for t in journal.get_trades_by_date() if t.get("outcome_pnl") is not None]
            # Use TOTAL P&L (outcome + partial) so a partially-booked winning trade isn't counted as a loss
            if len(today_closed) >= 3 and all(
                (t.get("outcome_pnl") or 0) + (t.get("partial_pnl") or 0) < 0
                for t in today_closed[-3:]
            ):
                last_ts_str = today_closed[-1].get("exit_timestamp") or today_closed[-1].get("timestamp", "")
                try:
                    last_ts = datetime.fromisoformat(last_ts_str)
                    if last_ts.tzinfo is None:
                        last_ts = last_ts.replace(tzinfo=IST)
                    pause_until = last_ts + timedelta(minutes=30)
                    if now_ist < pause_until:
                        new_entries_allowed = False
                        logger.info(
                            "3 consecutive losses — cooling off until %s",
                            pause_until.strftime("%H:%M IST"),
                        )
                except Exception:
                    pass

        # 5. (Profit target check moved below — needs fresh unrealised P&L from current cycle)

        # 6. Build position list for unrealised P&L tracking and agent context
        if config.DRY_RUN:
            open_positions    = _get_dry_run_open_positions(ltp_cache)
            positions         = open_positions
            portfolio_for_agent = {"net": open_positions, "day": []}
        else:
            positions         = portfolio.get("net", [])
            open_positions    = [p for p in positions if p.get("quantity", 0) != 0]
            portfolio_for_agent = portfolio

        unrealized = sum(float(p.get("pnl", 0)) for p in open_positions)
        risk_manager.update_unrealized_pnl(unrealized)

        # 7. Mechanical exit rules — replaces Claude hold/exit loop
        #    Target hit / Time stop / Sector collapse / VIX breakeven
        _check_mechanical_exits(today_pnl, india_vix, sector_perf, ltp_cache)
        today_pnl = risk_manager.get_today_pnl()   # refresh after any exits — includes current unrealised

        # 5. Gate: daily profit target — checked here so unrealised P&L is current cycle's value
        #    (today_pnl now includes unrealised updated at step 6 and exits at step 7)
        global _profit_target_alerted
        profit_target  = _compute_dynamic_profit_target(capital, india_vix)
        realized_pnl   = today_pnl.get("realized_pnl", 0)
        unrealized_pnl = today_pnl.get("unrealized_pnl", 0)
        combined_pnl   = realized_pnl + unrealized_pnl
        if combined_pnl >= profit_target:
            new_entries_allowed = False
            if not _profit_target_alerted:
                _profit_target_alerted = True
                target_pct = profit_target / capital * 100 if capital else 0
                alerts.send_alert(
                    "Daily profit target reached",
                    f"P&L ₹{combined_pnl:+.2f} (realized ₹{realized_pnl:+.2f} + "
                    f"unrealized ₹{unrealized_pnl:+.2f}) ≥ dynamic target ₹{profit_target:.2f} "
                    f"({target_pct:.1f}%) — protecting gains, no new entries today",
                    severity="INFO",
                    pnl_today=realized_pnl,
                )
                logger.info("Profit target hit (₹%.2f combined, dynamic target ₹%.2f) — new entries blocked",
                            combined_pnl, profit_target)
        else:
            if _profit_target_alerted:
                _profit_target_alerted = False
                logger.info(
                    "P&L ₹%.2f fell back below dynamic target ₹%.2f — entries re-enabled",
                    combined_pnl, profit_target,
                )

        if not new_entries_allowed:
            logger.info("New entries blocked — managing open positions only")
            return

        current_open = len(journal.get_open_trades())
        abs_ceiling = config.HARD_LIMITS["max_open_positions_max"]
        normal_max = config.AGENT_RISK_PARAMS["max_open_positions"]
        if current_open >= abs_ceiling:
            logger.info("Absolute position ceiling reached (%d/%d) — skipping scan", current_open, abs_ceiling)
            return

        market_data.set_vix_level(india_vix.get("level") if india_vix else None)

        # ----------------------------------------------------------------
        # Day classification — computed once per day at first cycle ≥ 9:30
        # ----------------------------------------------------------------
        global _day_type
        # (hour > 9) OR (9:30+) — the old `hour >= 9 and minute >= 30` skipped
        # classification for the first half of every later hour after a restart
        if _day_type is None and (
            now_ist.hour > 9 or (now_ist.hour == 9 and now_ist.minute >= 30)
        ):
            _day_type = _classify_day_type(india_vix, regime)
            _save_bot_state(day_type=_day_type)
        current_day_type = _day_type or "reversion"

        # ----------------------------------------------------------------
        # Multi-strategy scan — run appropriate scanner(s) based on day type
        # ----------------------------------------------------------------
        all_candidates: list[dict] = []

        active_universe = market_scanner.get_active_universe()

        # Mean-reversion scanner (BB + RSI) — runs every day type. On trend days
        # MR is the secondary strategy (as the agent's system prompt documents):
        # the regime gate still blocks entries in a trending_down market, and
        # without this, a trend day after the noon ORB cutoff had NO entry path.
        mr_candidates = market_data.scan_universe(active_universe)
        all_candidates.extend(mr_candidates)

        # ORB scanner — TREND days only (2+ signals), only between 9:45am and noon.
        # Mixed days (1 signal, e.g. gap only) are not reliable enough for breakout trading —
        # a gap without sustained ADX/VIX confirmation typically fades into chop.
        orb_window = (
            now_ist.hour == 9 and now_ist.minute >= 45
        ) or (
            10 <= now_ist.hour < config.ORB_ENTRY_CUTOFF_HOUR
        )
        if current_day_type == "trend" and orb_window:
            from strategy_orb import scan_orb_universe
            orb_candidates = scan_orb_universe(active_universe)
            all_candidates.extend(orb_candidates)

        if not all_candidates:
            logger.info(
                "No candidates from any strategy this cycle [day=%s]", current_day_type
            )
            return

        # Dedup by symbol — keep highest-scored candidate if same symbol appears in both scanners
        seen_symbols: set[str] = set()
        deduped: list[dict] = []
        for c in sorted(all_candidates, key=lambda x: x["score"], reverse=True):
            if c["symbol"] not in seen_symbols:
                seen_symbols.add(c["symbol"])
                deduped.append(c)
        all_candidates = deduped

        # Single Claude call per cycle — one entry decision per 5-minute window.
        # Prevents overtrading: at most ~30 entries per day even if every cycle fires.
        if config.DRY_RUN:
            portfolio_for_agent = {"net": _get_dry_run_open_positions(ltp_cache), "day": []}

        try:
            entry_decision = agent.decide_new_entry(
                candidates=all_candidates,
                portfolio=portfolio_for_agent,
                limits=limits,
                nifty_trend=nifty_trend,
                today_pnl=today_pnl,
                recent_trades=recent_trades,
                india_vix=india_vix,
                sector_perf=sector_perf,
                regime=regime,
                day_type=current_day_type,
            )
            action = entry_decision.get("action", "none").lower()
            if action != "buy":
                return

            chosen_symbol = entry_decision.get("symbol", "")
            chosen_candidate = next(
                (c for c in all_candidates if c["symbol"] == chosen_symbol), None
            )
            if chosen_candidate is None:
                logger.warning(
                    "Claude chose '%s' which is not in scan results — ignoring (hallucination guard)",
                    chosen_symbol,
                )
                return

            # High-confidence override: beyond normal_max, only execute if confidence
            # clears the override threshold — prevents marginal 5th/6th positions.
            confidence = float(entry_decision.get("confidence", 0))
            if current_open >= normal_max:
                if confidence < config.HIGH_CONFIDENCE_OVERRIDE_THRESHOLD:
                    logger.info(
                        "At normal max positions (%d) — confidence %.2f < %.2f threshold, skipping %s",
                        current_open, confidence, config.HIGH_CONFIDENCE_OVERRIDE_THRESHOLD, chosen_symbol,
                    )
                    return
                logger.info(
                    "HIGH-CONFIDENCE OVERRIDE: %d open positions, confidence %.2f ≥ %.2f — allowing entry on %s",
                    current_open, confidence, config.HIGH_CONFIDENCE_OVERRIDE_THRESHOLD, chosen_symbol,
                )

            # Inject regime size multiplier so _execute_decision can apply it
            entry_decision["_regime_size_multiplier"] = regime.get("size_multiplier", 1.0)
            _execute_decision(entry_decision, limits, today_pnl, candidate=chosen_candidate)

        except Exception as exc:
            logger.error("Claude entry decision failed: %s", exc)
            alerts.send_alert(
                "Claude API failure",
                f"Entry decision skipped: {exc}",
                severity="WARNING",
                pnl_today=today_pnl.get("realized_pnl"),
            )

    except KiteConnectionError as exc:
        logger.critical("Kite MCP connection failed: %s", exc)
        alerts.send_alert(
            "Kite MCP connection failed",
            str(exc),
            severity="CRITICAL",
        )
    except Exception as exc:
        tb = traceback.format_exc()
        logger.critical("Unhandled exception in agent cycle: %s\n%s", exc, tb)
        alerts.send_alert(
            "Bot cycle crash",
            f"{type(exc).__name__}: {exc}\n{tb[-300:]}",
            severity="CRITICAL",
        )


def _size_buy_position(
    symbol: str,
    price_est: float,
    sl_price: float,
    claude_qty: int,
    limits: dict,
    regime_mult: float,
    candidate: Optional[dict],
) -> tuple[int, float]:
    """
    Risk-based BUY sizing — pure math, no orders placed (unit-testable).

    All multipliers (regime × tier × win-rate) scale the risk budget BEFORE
    quantity is computed, then two HARD ceilings clamp the result so no
    multiplier stack can breach them:
      capital-at-risk  ≤ HARD_LIMITS per_trade_stop_loss_pct_max
      position value   ≤ HARD_LIMITS position_size_pct_max × capital
    (The pre-2026-06-12 code applied the win-rate multiplier to quantity AFTER
    risk sizing, silently pushing risk-at-stop past per_trade_stop_loss_pct.)

    Returns (quantity, win_rate) — win_rate feeds the post-fill R:R target.
    """
    # Win-rate multiplier — rolling 60-day backtest edge per stock
    profile = weekly_backtest.load_profiles().get(symbol, {})
    win_rate = 0.50
    wr_mult = 1.0
    if profile:
        win_rate = float(profile.get("win_rate", 0.50))
        if win_rate >= 0.65:
            wr_mult = 1.20   # proven intraday edge — size up
        elif win_rate >= 0.55:
            wr_mult = 1.10
        elif win_rate < 0.45:
            wr_mult = 0.85   # below-average — size down

    if price_est <= 0:
        return claude_qty, win_rate   # no live price — keep Claude's qty (legacy behaviour)

    # Tier multiplier — setup quality by RSI band (MR only; ORB = 1.0)
    tier_mult = 1.0
    tier_label = "N/A"
    if candidate and candidate.get("direction") == "buy":
        rsi = float(candidate.get("rsi") or 50.0)
        if candidate.get("strategy_type", "mr") == "mr":
            if rsi < 25:
                tier_mult, tier_label = config.TIER_SIZE_MULT_T1, "T1"
            elif rsi < 30:
                tier_mult, tier_label = config.TIER_SIZE_MULT_T2, "T2"
            else:
                tier_mult, tier_label = config.TIER_SIZE_MULT_T3, "T3"

    size_mult = regime_mult * tier_mult * wr_mult

    risk_pct = min(
        config.AGENT_RISK_PARAMS["per_trade_stop_loss_pct"] * size_mult,
        config.HARD_LIMITS["per_trade_stop_loss_pct_max"],
    )
    capital_cap = min(
        limits["max_position_size"] * size_mult,
        limits["current_capital"] * config.HARD_LIMITS["position_size_pct_max"],
    )

    if sl_price > 0 and price_est > sl_price:
        risk_amount = limits["current_capital"] * risk_pct
        risk_per_share = price_est - sl_price
        qty_by_risk = int(risk_amount / risk_per_share)
        qty_by_capital = int(capital_cap // price_est)
        quantity = max(1, min(qty_by_risk, qty_by_capital, claude_qty))
        logger.info(
            "Risk sizing: %s price=₹%.2f sl=₹%.2f risk/share=₹%.2f "
            "regime=%.2f tier=%s(%.2f) wr=%.0f%%(×%.2f) → risk=%.2f%% qty=%d",
            symbol, price_est, sl_price, risk_per_share,
            regime_mult, tier_label, tier_mult,
            win_rate * 100, wr_mult, risk_pct * 100, quantity,
        )
        return quantity, win_rate

    # No usable SL distance — cap by position value only
    return min(claude_qty, int(capital_cap // price_est)), win_rate


def _execute_decision(
    decision: dict,
    limits: dict,
    today_pnl: dict,
    candidate: Optional[dict] = None,
) -> None:
    """
    Execute a validated Claude decision: place orders, update journal, apply risk params.
    `candidate` is the scanner's signal snapshot for this symbol — stored for bandit learning.
    """
    action = decision.get("action", "none").lower()

    # Apply risk param changes if Claude requested them
    param_changes = decision.get("risk_param_changes")
    if param_changes and isinstance(param_changes, dict):
        # Snapshot BEFORE applying so the alert shows the true delta
        old_vals = {k: config.AGENT_RISK_PARAMS[k] for k in param_changes if k in config.AGENT_RISK_PARAMS}
        applied = risk_manager.apply_risk_param_changes(param_changes)
        if applied:
            alerts.send_alert(
                "Risk params changed by Claude",
                f"Old: {old_vals} → New: {applied}\nReason: {param_changes.get('reason', '')}",
                severity="WARNING",
                pnl_today=today_pnl.get("realized_pnl"),
            )

    if action in ("none", "hold"):
        logger.info("Decision: %s — no order placed", action)
        return

    if action == "halt":
        logger.warning("Claude returned HALT — stopping trading today")
        risk_manager._halt_today()
        if config.DRY_RUN:
            _dry_run_squareoff_all(reason="claude_halt")
        else:
            risk_manager.auto_squareoff_all(_kite)
        alerts.send_alert(
            "Claude requested trading halt",
            decision.get("reasoning", ""),
            severity="CRITICAL",
            pnl_today=today_pnl.get("realized_pnl"),
        )
        return

    if action in ("squareoff", "sell", "buy"):
        symbol = decision.get("symbol", "")
        exchange = decision.get("exchange", "NSE")
        quantity = int(decision.get("quantity", 0))
        order_type = decision.get("order_type", "MARKET")
        price = decision.get("price")
        stop_loss = decision.get("stop_loss")
        trade_type = decision.get("trade_type", "intraday")
        confidence = float(decision.get("confidence", 0))

        if not symbol or quantity <= 0:
            logger.warning("Invalid decision — missing symbol or quantity: %s", decision)
            return

        # --- Per-symbol daily entry cap ---
        if action == "buy":
            entries_today = _traded_symbols_today.get(symbol, 0)
            if entries_today >= config.MAX_ENTRIES_PER_SYMBOL_PER_DAY:
                logger.info(
                    "Daily entry cap reached: %s already entered %d/%d times today",
                    symbol, entries_today, config.MAX_ENTRIES_PER_SYMBOL_PER_DAY,
                )
                return
            # Block re-entry if the last closed trade on this symbol today was a loss
            if entries_today >= 1:
                today_trades = [
                    t for t in journal.get_trades_by_date()
                    if t.get("symbol") == symbol and t.get("outcome_pnl") is not None
                ]
                if today_trades:
                    last = today_trades[-1]
                    last_total = (last.get("outcome_pnl") or 0) + (last.get("partial_pnl") or 0)
                    if last_total < 0:
                        logger.info(
                            "Re-entry blocked: %s last trade today was a net loss (₹%.2f) — no averaging into losers",
                            symbol, last_total,
                        )
                        return

        # --- Sector diversification gate: max MAX_POSITIONS_PER_SECTOR per sector ---
        if action == "buy":
            symbol_sector = config.SECTOR_MAP.get(symbol)
            if symbol_sector:
                sector_count = sum(
                    1 for t in journal.get_open_trades()
                    if config.SECTOR_MAP.get(t["symbol"]) == symbol_sector
                )
                if sector_count >= config.MAX_POSITIONS_PER_SECTOR:
                    logger.info(
                        "Sector gate: %d/%d %s positions open — skipping %s",
                        sector_count, config.MAX_POSITIONS_PER_SECTOR, symbol_sector, symbol,
                    )
                    return

        # --- Correlation-collapse guard: if 2+ open positions are bleeding
        # >0.5%, the broader market is dragging things down. New entries
        # here are likely to be correlated losses. Skip until conditions clear.
        if action == "buy":
            open_trades = journal.get_open_trades()
            bleeders = 0
            for t in open_trades:
                e = float(t.get("entry_price") or 0)
                if e <= 0:
                    continue
                try:
                    quote = _kite.get_quote(t["symbol"])
                    lp = float(quote.get(f"NSE:{t['symbol']}", {}).get("last_price", 0) or 0)
                except Exception:
                    lp = market_data.get_ltp(t["symbol"]) or 0
                if lp > 0 and (lp - e) / e < -0.005:
                    bleeders += 1
            if bleeders >= 2:
                logger.info(
                    "Correlation guard: %d open positions bleeding >0.5%% — skipping %s",
                    bleeders, symbol,
                )
                return

        # --- Confidence gate: skip low-conviction BUY orders ---
        if action == "buy" and confidence < config.MIN_ENTRY_CONFIDENCE:
            logger.info(
                "Low-confidence BUY skipped: %s confidence=%.2f (min %.2f)",
                symbol, confidence, config.MIN_ENTRY_CONFIDENCE,
            )
            return

        # --- Risk-based position sizing for BUY orders ---
        # All multipliers are folded into the risk budget inside
        # _size_buy_position, then clamped to HARD_LIMITS — see its docstring.
        _win_rate = 0.50   # also used post-fill for the win-rate R:R target
        if action == "buy":
            price_est = float(price or 0)
            if price_est <= 0:
                try:
                    quote = _kite.get_quote(symbol)
                    price_est = float(
                        quote.get(f"NSE:{symbol}", {}).get("last_price", 0) or 0
                    )
                except Exception:
                    price_est = market_data.get_ltp(symbol)

            quantity, _win_rate = _size_buy_position(
                symbol=symbol,
                price_est=price_est,
                sl_price=float(stop_loss or 0),
                claude_qty=quantity,
                limits=limits,
                regime_mult=float(decision.get("_regime_size_multiplier", 1.0)),
                candidate=candidate,
            )
            if quantity <= 0:
                logger.warning("Position too small after sizing for %s — skipping", symbol)
                return

        kite_action = "BUY" if action == "buy" else "SELL"

        try:
            order_id = _kite.place_order(
                symbol=symbol,
                exchange=exchange,
                action=kite_action,
                quantity=quantity,
                order_type=order_type,
                price=price if order_type == "LIMIT" else None,
                trade_type=trade_type,
            )
        except KiteConnectionError as exc:
            logger.error("Order placement failed for %s: %s", symbol, exc)
            alerts.send_alert(
                "Order placement failed",
                f"{symbol} {kite_action} x{quantity}: {exc}",
                severity="CRITICAL",
                pnl_today=today_pnl.get("realized_pnl"),
            )
            return

        # --- Verify the order actually filled ---
        fill_price = _wait_for_fill(order_id)
        if fill_price is None:
            # Rejected or timed out — do not journal, send alert
            alerts.send_alert(
                f"Order rejected/unconfirmed: {kite_action} {symbol}",
                f"order_id={order_id} qty={quantity} — not journaled",
                severity="WARNING",
                pnl_today=today_pnl.get("realized_pnl"),
            )
            return

        # --- BUY path: place SL, journal entry ---
        if action == "buy":
            # Guard: price may have dropped between scanner scan and actual fill.
            # If SL >= fill_price the exchange would reject it (or in DRY_RUN it
            # triggers instantly, recording a fake profit). Close and bail out.
            if stop_loss and float(stop_loss) >= fill_price:
                logger.critical(
                    "INVALID SL for %s: stop_loss ₹%.2f >= fill_price ₹%.2f "
                    "— price moved between scan and fill; closing position immediately",
                    symbol, float(stop_loss), fill_price,
                )
                alerts.send_alert(
                    f"Invalid SL rejected: {symbol}",
                    f"SL ₹{stop_loss} ≥ fill ₹{fill_price:.2f} (price dropped between scan and fill) "
                    f"— position closed immediately, no journal entry",
                    severity="CRITICAL",
                    pnl_today=today_pnl.get("realized_pnl"),
                )
                try:
                    _kite.place_order(
                        symbol=symbol, exchange=exchange, action="SELL",
                        quantity=quantity, order_type="MARKET",
                        price=None, trade_type=trade_type,
                    )
                except Exception as close_exc:
                    logger.critical("Emergency close for invalid SL also failed: %s", close_exc)
                return

            sl_order_id = ""
            if stop_loss:
                try:
                    sl_order_id = _kite.place_sl_order(
                        symbol=symbol,
                        exchange=exchange,
                        action="SELL",
                        quantity=quantity,
                        trigger_price=round(float(stop_loss), 2),
                        trade_type=trade_type,
                    )
                except KiteConnectionError as exc:
                    logger.critical(
                        "SL order FAILED for %s — closing position immediately: %s", symbol, exc
                    )
                    alerts.send_alert(
                        "SL order failed — position closed",
                        f"{symbol}: SL placement failed ({exc}). Closing position.",
                        severity="CRITICAL",
                        pnl_today=today_pnl.get("realized_pnl"),
                    )
                    try:
                        _kite.place_order(
                            symbol=symbol, exchange=exchange, action="SELL",
                            quantity=quantity, order_type="MARKET",
                            price=None, trade_type=trade_type,
                        )
                    except Exception as close_exc:
                        logger.critical("Emergency close also failed: %s", close_exc)
                    return

            # Fixed near-bounce target (2026-06-17): live MFE data shows bounces
            # peak ~+1.0-1.4R then reverse. Book the full position right at the
            # floor every winner reaches (+1.0R); a tiny tilt lets proven stocks
            # aim a hair higher. The old 1.5-2.0R targets were never reached and
            # the trade round-tripped to the stop.
            if stop_loss and fill_price:
                _sl_dist = fill_price - float(stop_loss)
                if _sl_dist > 0:
                    _rr = 1.10 if _win_rate >= 0.60 else 1.00
                    _adj_target = round(fill_price + _rr * _sl_dist, 2)
                    logger.info(
                        "Bounce target: %s win=%.0f%% → %.2f× risk | SL=₹%.2f T=₹%.2f (full exit)",
                        symbol, _win_rate * 100, _rr, float(stop_loss), _adj_target,
                    )
                    decision["target"] = _adj_target

            trade_record = {
                **decision,
                "price": fill_price,   # use actual fill price, not Claude's estimate
                "kite_order_id": order_id,
                "kite_sl_order_id": sl_order_id,
                "atr": candidate.get("atr") if candidate else None,
                "strategy_type": (candidate.get("strategy_type") or "mr") if candidate else "mr",
            }
            journal.log_trade(trade_record)
            # Store scanner signals for bandit weight learning
            if candidate:
                signals_snapshot = {
                    "bb":          bool(candidate.get("bb_signal", False)),
                    "stoch_cross": bool(candidate.get("stoch_signal", False)),
                    "stoch_k":     float(candidate.get("stoch_k", 50)),
                    "rsi":         float(candidate.get("rsi", 50)),
                    "vol_ratio":   float(candidate.get("volume_ratio", 1.0)),
                    "macd_bull":   candidate.get("macd_cross") == "bullish",
                    "vwap":        float(candidate.get("vwap") or 0),
                    "close":       float(candidate.get("close", 0)),
                    "ema_bull":    candidate.get("ema_trend") == "bullish",
                    "daily_bull":  candidate.get("daily_trend") == "bullish",
                    "score":       float(candidate.get("score", 0)),
                }
                journal.log_entry_signals(order_id, signals_snapshot)
            _traded_symbols_today[symbol] = _traded_symbols_today.get(symbol, 0) + 1
            est_charges = _trade_charges(fill_price, fill_price, quantity)  # break-even estimate
            alerts.send_alert(
                f"Trade placed: BUY {symbol}",
                (
                    f"Qty: {quantity} | Fill: ₹{fill_price:.2f} | "
                    f"SL: ₹{stop_loss} | Target: ₹{decision.get('target')} | "
                    f"Est. charges: ₹{est_charges:.2f} | "
                    f"{decision.get('reasoning', '')[:100]}"
                ),
                severity="INFO",
                pnl_today=today_pnl.get("realized_pnl"),
            )

        # --- SELL / SQUAREOFF path: record outcome ---
        else:
            # Find the matching open journal trade for this symbol
            open_trades = journal.get_open_trades()
            open_trade = next(
                (t for t in open_trades if t["symbol"] == symbol), None
            )
            exit_pnl: Optional[float] = None
            pnl_detail = ""
            if open_trade:
                entry_price = float(open_trade.get("entry_price") or 0)
                orig_qty = int(open_trade.get("quantity", quantity))
                is_long = open_trade.get("action", "buy").lower() == "buy"
                gross_pnl = (
                    (fill_price - entry_price) * orig_qty
                    if is_long
                    else (entry_price - fill_price) * orig_qty
                )
                charges  = _trade_charges(entry_price, fill_price, orig_qty)
                exit_pnl = round(gross_pnl - charges, 2)
                journal.update_outcome(open_trade["kite_order_id"], fill_price, exit_pnl,
                                       exit_reason="claude_sell")
                risk_manager.record_trade_pnl(exit_pnl)
                pnl_detail = f" | P&L {_pnl_str(gross_pnl, charges)}"
                logger.info(
                    "Exit recorded: %s | fill ₹%.2f | P&L %s",
                    symbol, fill_price, _pnl_str(gross_pnl, charges),
                )
            else:
                logger.warning("No open journal trade found for %s at exit", symbol)

            alerts.send_alert(
                f"Trade closed: SELL {symbol}",
                f"Qty: {quantity} | Exit: ₹{fill_price:.2f}{pnl_detail}",
                severity="INFO",
                pnl_today=today_pnl.get("realized_pnl"),
            )


def _dry_run_squareoff_all(reason: str = "eod_squareoff") -> None:
    """
    DRY_RUN equivalent of auto_squareoff_all.
    Closes all open journal positions at current live price (yfinance LTP).
    `reason` distinguishes EOD squareoff / loss-limit halt / Claude halt in the journal.
    """
    open_positions = _get_dry_run_open_positions()
    if not open_positions:
        return
    open_trades = {
        t["symbol"]: t
        for t in journal.get_open_trades()
        if (t.get("kite_order_id", "") or "").startswith("DRYRUN_")
    }
    for pos in open_positions:
        symbol = pos["tradingsymbol"]
        ltp = float(pos.get("last_price") or pos.get("average_price") or 0)
        entry_price = float(pos["average_price"])
        qty = int(pos["quantity"])
        gross_pnl = round((ltp - entry_price) * qty, 2)
        charges   = _trade_charges(entry_price, ltp, qty)
        net_pnl   = round(gross_pnl - charges, 2)
        trade = open_trades.get(symbol)
        if not trade:
            continue
        journal.update_outcome(trade["kite_order_id"], ltp, net_pnl, exit_reason=reason)
        risk_manager.record_trade_pnl(net_pnl)
        logger.info("[DRY RUN] Squareoff: %s qty=%d @ ₹%.2f | P&L %s",
                    symbol, qty, ltp, _pnl_str(gross_pnl, charges))
        today_pnl = risk_manager.get_today_pnl()
        alerts.send_alert(
            f"[DRY RUN] Squareoff: {symbol}",
            f"Qty {qty} | Exit ₹{ltp:.2f} | P&L {_pnl_str(gross_pnl, charges)}",
            severity="INFO",
            pnl_today=today_pnl.get("realized_pnl"),
        )


def _job_squareoff() -> None:
    """3:00pm IST — close all intraday positions."""
    if not market_data.is_market_open_today():
        return
    logger.info("3:00pm squareoff triggered")
    try:
        if config.DRY_RUN:
            _dry_run_squareoff_all()
        else:
            risk_manager.auto_squareoff_all(_kite)
    except Exception as exc:
        logger.error("Squareoff job failed: %s", exc)


def _job_daily_learning() -> None:
    """4:00pm IST — post-market learning cycle."""
    if not market_data.is_market_open_today():
        return
    logger.info("Post-market learning cycle triggered")
    # Mark done BEFORE running so a second restart at exactly 4pm doesn't double-fire
    _save_bot_state(learning_done=True)
    try:
        lessons = learning.run_daily_learning()
        if lessons:
            rules = lessons.get("rules_for_tomorrow", [])
            summary = lessons.get("summary", "")
            wins = lessons.get("wins", 0)
            losses = lessons.get("losses", 0)
            net_pnl = lessons.get("net_pnl", 0.0)
            rules_text = "\n".join(f"• {r}" for r in rules) if rules else "None"
            weight_changes = lessons.get("signal_weight_changes", {})
            weight_text = ""
            if weight_changes:
                lines = [f"  {s}: {v['old']}→{v['new']} ({v['win_rate']}% win, n={v['n']})"
                         for s, v in weight_changes.items()]
                weight_text = "\n\nSignal weights updated:\n" + "\n".join(lines)
            alerts.send_alert(
                f"Daily Learning Complete — {wins}W/{losses}L",
                f"{summary}\nNet P&L: ₹{net_pnl:+.2f}\n\nRules for tomorrow:\n{rules_text}{weight_text}",
                severity="INFO",
            )
        else:
            alerts.send_alert(
                "Daily Learning Failed",
                "Post-market analysis could not be completed (Claude returned invalid JSON or API error). "
                "No strategy notes saved for today. Check logs for details.",
                severity="WARNING",
            )
    except Exception as exc:
        logger.error("Daily learning job failed: %s", exc)


def _job_weekly_profile_update() -> None:
    """Sunday 8:00pm IST — refresh per-stock intraday profiles from 60-day rolling backtest."""
    logger.info("Weekly stock profile update starting")
    try:
        weekly_backtest.run_weekly_update(
            notify_fn=lambda msg: alerts.send_alert("Weekly Profile Update", msg, severity="INFO")
        )
    except Exception as exc:
        logger.error("Weekly profile update failed: %s", exc)
        alerts.send_alert(
            "Weekly Profile Update Failed",
            f"stock_profiles.json was NOT updated. Error: {exc}",
            severity="WARNING",
        )


def _job_morning_briefing() -> None:
    """9:00am IST — pre-market intelligence briefing (macro + profiles + live scan)."""
    if not market_data.is_market_open_today():
        return
    try:
        # Generate and save the strategic briefing (macro + backtest-ranked opportunities)
        briefing = market_briefing.generate_briefing()

        # Run the live pre-market scan (VIX multiplier already set by generate_briefing)
        candidates = market_data.scan_universe(market_scanner.get_active_universe())

        nifty_trend = briefing.get("nifty_trend", "neutral")
        vix_lvl     = briefing.get("vix", {}).get("level", "N/A")
        regime_name = briefing.get("regime", {}).get("name", "choppy").upper()
        focus       = briefing.get("focus_sectors", [])
        avoid       = briefing.get("avoid_sectors", [])
        ops         = briefing.get("opportunities", [])[:5]

        date_str   = datetime.now(IST).strftime("%d %b %Y")
        div        = "─" * 30
        nifty_icon = "📈" if nifty_trend == "bullish" else "📉" if nifty_trend == "bearish" else "➡️"

        lines = [
            f"🌅 <b>Morning Briefing — {date_str}</b>",
            f"<code>{div}</code>",
            f"{nifty_icon} Nifty: <b>{nifty_trend.upper()}</b>  |  VIX: <b>{vix_lvl}</b>  |  Regime: <b>{regime_name}</b>",
        ]

        if focus:
            lines.append("📗 Focus: " + "  ".join(
                f"<b>{s['sector']}</b>({s['change_pct']:+.1f}%)" for s in focus[:3]
            ))
        if avoid:
            lines.append("📕 Avoid: " + "  ".join(
                f"{s['sector']}({s['change_pct']:+.1f}%)" for s in avoid[:3]
            ))

        if ops:
            lines.append(f"<code>{div}</code>")
            lines.append("🏆 <b>Top opportunities (backtest-ranked):</b>")
            for o in ops:
                tier = (
                    "×1.2 R:R=2.0" if o["win_rate"] >= 0.65 else
                    "×1.1 R:R=1.75" if o["win_rate"] >= 0.55 else
                    "×1.0 R:R=1.5"
                )
                lines.append(
                    f"  • <b>{o['symbol']}</b>  win={o['win_rate']*100:.0f}%  "
                    f"{o['sector']}({o['sector_change_pct']:+.1f}%)  [{tier}]"
                )

        if candidates:
            lines.append(f"<code>{div}</code>")
            lines.append("👀 <b>Live pre-market signals:</b>")
            for c in candidates[:5]:
                rsi_flag = "🔥" if c["rsi"] < 25 else ""
                lines.append(
                    f"  • <b>{c['symbol']}</b>  RSI {c['rsi']:.0f}{rsi_flag}  "
                    f"vol {c['volume_ratio']:.1f}×  ₹{c['close']:,.0f}  score {c['score']}"
                )
        else:
            lines.append("No strong pre-market signals.")

        guidance = briefing.get("session_guidance", "")
        if guidance:
            lines.append(f"<code>{div}</code>")
            lines.append(f"💡 {guidance}")

        alerts.send_daily_summary("\n".join(lines))
        logger.info("Morning briefing sent — %d candidates, %d ranked opportunities", len(candidates), len(ops))
    except Exception as exc:
        logger.error("Morning briefing failed: %s", exc)


def _job_heartbeat() -> None:
    """Every 10 min during market hours — alert if no cycle completed in 15+ min."""
    if not market_data.is_market_open_today():
        return
    now_ist = datetime.now(IST)
    active_start = now_ist.replace(hour=9, minute=30, second=0, microsecond=0)
    active_end   = now_ist.replace(hour=15, minute=0, second=0, microsecond=0)
    if not (active_start <= now_ist <= active_end):
        return

    state = _load_bot_state()
    last_cycle = state.get("last_cycle_ist")
    if not last_cycle:
        return
    try:
        last_dt = datetime.fromisoformat(last_cycle)
        if last_dt.tzinfo is None:
            last_dt = last_dt.replace(tzinfo=IST)
        elapsed_min = (now_ist - last_dt).total_seconds() / 60
        if elapsed_min > 15:
            alerts.send_alert(
                "Heartbeat — Bot may be stuck",
                f"No cycle completed in {elapsed_min:.0f} min. Last: {last_cycle[:16]}",
                severity="CRITICAL",
            )
    except Exception as exc:
        logger.error("Heartbeat check failed: %s", exc)


def _job_daily_summary() -> None:
    """3:30pm IST — generate and send daily summary."""
    if not market_data.is_market_open_today():
        return
    try:
        # Reconcile any positions closed by the 3pm squareoff job
        # (auto_squareoff_all places orders but doesn't wait for fills)
        time.sleep(30)  # give exchange 30s to confirm fills
        _reconcile_sl_fills()

        summary = journal.get_daily_summary()
        today_pnl = risk_manager.get_today_pnl()

        capital_end = risk_manager.compute_current_capital(_kite)
        wins = summary.get("wins", 0)
        losses = summary.get("losses", 0)
        total = summary.get("total", 0)
        realized = summary.get("realized_pnl", 0.0)
        best = summary.get("best_trade")
        worst = summary.get("worst_trade")
        limit_hit = today_pnl.get("halted", False)
        win_rate = f"{wins/total*100:.0f}%" if total > 0 else "—"
        pnl_icon = "🟢" if realized >= 0 else "🔴"
        div = "─" * 30

        def _esc(s: str) -> str:
            return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

        best_str = f"<b>{best['symbol']}</b> +₹{best['pnl']:,.2f}" if best else "—"
        worst_str = f"<b>{worst['symbol']}</b> ₹{worst['pnl']:,.2f}" if worst else "—"

        # Take only the first self-correction note, truncated — avoids giant/broken messages
        raw_notes = summary.get("self_correction_notes", [])
        notes_plain = raw_notes[0][:120] + "…" if raw_notes else "—"
        notes_html = _esc(notes_plain)

        plain = (
            f"Daily Summary — {summary['date']}\n"
            f"Capital: ₹{capital_end:,.2f} | P&L: ₹{realized:+.2f}\n"
            f"Trades: {total} ({wins}W/{losses}L) Win rate: {win_rate}\n"
            f"Best: {best['symbol'] if best else 'N/A'} | "
            f"Worst: {worst['symbol'] if worst else 'N/A'}\n"
            f"Limit hit: {'Yes' if limit_hit else 'No'} | Notes: {notes_plain}"
        )

        # R:R health metrics — validates fix #3 (1R partial / 2.5R target)
        try:
            rr_metrics = learning.compute_rr_health(lookback_n=20)
            rr_block   = learning.format_rr_health_block(rr_metrics)
        except Exception as exc:
            logger.warning("R:R health computation failed: %s", exc)
            rr_block = ""

        # Kill-criteria tracker — expectancy in R since the clean-data start.
        # This is THE go/no-go number; everything else is commentary.
        kill_block = ""
        try:
            kc = config.KILL_CRITERIA
            exp = journal.get_expectancy_stats(kc["clean_data_start"])
            if exp["n"] > 0:
                verdict = "✅ above" if exp["expectancy_r"] > kc["min_expectancy_r"] else "❌ below"
                kill_block = (
                    f"🎯 <b>Kill criteria</b> (since {kc['clean_data_start']}):\n"
                    f"   {exp['n']}/{kc['min_trades']} trades | "
                    f"expectancy <b>{exp['expectancy_r']:+.2f}R</b> "
                    f"({verdict} {kc['min_expectancy_r']:+.1f}R bar) | "
                    f"total {exp['total_r']:+.1f}R, {exp['wins']}W/{exp['n'] - exp['wins']}L"
                )
        except Exception as exc:
            logger.warning("Kill-criteria stats failed: %s", exc)

        # Exit-reason autopsy for today — which rule made/lost the money
        exit_block = ""
        try:
            reasons = journal.get_exit_reason_breakdown()
            if reasons:
                lines = [f"   {r['reason']:<18} {r['n']:>2}× ₹{r['net_pnl']:+,.0f}" for r in reasons]
                exit_block = "🚪 <b>Exits by reason</b>:\n<code>" + "\n".join(lines) + "</code>"
        except Exception as exc:
            logger.warning("Exit-reason breakdown failed: %s", exc)

        # Claude API spend today — the bot must out-earn its own brain
        api_block = ""
        try:
            api = journal.get_api_cost()
            if api["calls"] > 0:
                api_block = (
                    f"🤖 API cost today: <b>₹{api['cost_inr']:,.2f}</b> "
                    f"({api['calls']} calls) → net after brain: "
                    f"<b>₹{realized - api['cost_inr']:+,.2f}</b>"
                )
        except Exception as exc:
            logger.warning("API cost summary failed: %s", exc)

        html = (
            f"📅 <b>Daily Summary — {summary['date']}</b>\n"
            f"<code>{div}</code>\n"
            f"💼 Capital:  <b>₹{capital_end:,.2f}</b>\n"
            f"{pnl_icon} P&amp;L:     <b>₹{realized:+,.2f}</b>\n"
            f"<code>{div}</code>\n"
            f"📈 Trades:   {total}  ({wins}W / {losses}L)  Win rate: <b>{win_rate}</b>\n"
            f"🏆 Best:     {best_str}\n"
            f"💀 Worst:    {worst_str}\n"
            f"<code>{div}</code>\n"
            + (f"{rr_block}\n<code>{div}</code>\n" if rr_block else "")
            + (f"{kill_block}\n<code>{div}</code>\n" if kill_block else "")
            + (f"{exit_block}\n<code>{div}</code>\n" if exit_block else "")
            + (f"{api_block}\n<code>{div}</code>\n" if api_block else "")
            + (f"🛑 <b>Daily loss limit hit</b>\n" if limit_hit else "")
            + f"🧠 <i>{notes_html}</i>"
        )

        print(plain)
        logger.info("Daily summary generated")
        alerts.send_daily_summary(html)

    except Exception as exc:
        logger.error("Daily summary job failed: %s", exc)


def _job_market_scan() -> None:
    """3:35pm IST — fetch NSE top movers, save to DB, promote emerging stocks,
    send Telegram digest."""
    if not market_data.is_market_open_today():
        return
    try:
        market_scanner.init_scanner_db()
        market_scanner.bootstrap_universe_seed()  # idempotent — only adds new seed syms

        msg = market_scanner.run_daily_scan()

        # Daily ADD step — promote symbols meeting all promotion thresholds.
        promoted = market_scanner.promote_emerging_stocks()
        if promoted:
            lines = ["", "─" * 28, "⭐ <b>Universe additions today:</b>"]
            for p in promoted:
                lines.append(
                    f"  +<b>{p['symbol']}</b> — seen {p['appearances']}× | "
                    f"vol ₹{p['avg_vol_cr']:.0f}Cr | avg {p['avg_pct']:+.1f}%"
                )
            msg = (msg or "") + "\n".join(lines)

        if msg:
            alerts.send_daily_summary(msg)
            logger.info("Market scan complete and sent (+%d promotions)", len(promoted))
        else:
            logger.warning("Market scan returned empty message")
    except Exception as exc:
        logger.error("Market scan job failed: %s", exc)


def _job_universe_cleanup() -> None:
    """Sun 8pm IST — weekly REMOVE pass. Probation losers, demote stale ones."""
    try:
        market_scanner.init_scanner_db()
        result = market_scanner.evaluate_universe_removals()

        if not (result["to_probation"] or result["removed"] or result["rehabilitated"]):
            logger.info("Universe cleanup: no changes")
            return

        lines = ["🧹 <b>Universe Cleanup — Weekly</b>", "─" * 28]

        if result["removed"]:
            lines.append("❌ <b>Removed:</b>")
            for r in result["removed"]:
                lines.append(
                    f"  −<b>{r['symbol']}</b> ({r['trades']} trades, "
                    f"₹{r['net_pnl']:+.0f}) — {r['reason']}"
                )

        if result["to_probation"]:
            lines.append("⚠️ <b>Probation (7-day grace):</b>")
            for p in result["to_probation"]:
                lines.append(
                    f"  ⏳ <b>{p['symbol']}</b> ({p['trades']} trades, "
                    f"₹{p['net_pnl']:+.0f}) — {p['reason']}"
                )

        if result["rehabilitated"]:
            lines.append("✅ <b>Rehabilitated:</b>")
            for r in result["rehabilitated"]:
                lines.append(
                    f"  ✓ <b>{r['symbol']}</b> ({r['trades']} trades, ₹{r['net_pnl']:+.0f})"
                )

        snap = market_scanner.get_universe_snapshot()
        lines.append("─" * 28)
        lines.append(f"Active universe: <b>{snap.get('active_total', 0)}</b> symbols")

        alerts.send_daily_summary("\n".join(lines))
        logger.info(
            "Universe cleanup sent: %d probation, %d removed, %d rehabilitated",
            len(result["to_probation"]), len(result["removed"]),
            len(result["rehabilitated"]),
        )
    except Exception as exc:
        logger.error("Universe cleanup job failed: %s", exc)


# ===========================================================================
# SWING TRADING (2026-06-18) — once-a-day delivery (CNC) cycle with persistent
# GTT brackets. Replaces the intraday loop when config.SWING_MODE is True.
# Reuses the kept platform: _wait_for_fill, charges, journal, risk, alerts.
# ===========================================================================

def _swing_ltp(symbol: str) -> float:
    """Best-effort current price for a symbol (Kite quote → yfinance)."""
    try:
        q = _kite.get_quote(symbol)
        p = float(q.get(f"NSE:{symbol}", {}).get("last_price", 0) or 0)
        if p > 0:
            return p
    except Exception:
        pass
    try:
        return market_data.get_ltp(symbol) or 0.0
    except Exception:
        return 0.0


def _swing_days_held(trade: dict) -> int:
    """Calendar days since entry (the max-hold budget below is calendar-adjusted)."""
    try:
        e = datetime.fromisoformat(trade.get("timestamp", ""))
        if e.tzinfo is None:
            e = e.replace(tzinfo=IST)
        return (datetime.now(IST).date() - e.date()).days
    except Exception:
        return 0


def _swing_exit(trade: dict, exit_price: float, reason: str) -> None:
    """Close a swing position: cancel the GTT + market-sell (live, for non-GTT
    exits like max-hold), record P&L, journal, alert. In DRY_RUN just books it."""
    symbol = trade["symbol"]
    qty    = int(trade.get("quantity") or 0)
    entry  = float(trade.get("entry_price") or 0)
    oid    = trade.get("kite_order_id", "")
    gtt_id = trade.get("kite_sl_order_id", "")   # GTT trigger id stored here

    # A stop/target exit is executed by the GTT on the exchange already. Only a
    # max-hold/manual exit needs us to cancel the GTT and sell at market.
    if not config.DRY_RUN and not reason.startswith(("sl_hit", "target_hit")):
        if gtt_id:
            try:
                _kite.delete_gtt(gtt_id)
            except Exception as exc:
                logger.warning("Swing: GTT cancel failed for %s: %s", symbol, exc)
        try:
            _kite.place_order(symbol=symbol, exchange=trade.get("exchange", "NSE"),
                              action="SELL", quantity=qty, order_type="MARKET",
                              price=None, trade_type="delivery")
        except Exception as exc:
            logger.error("Swing: exit market-sell failed for %s: %s", symbol, exc)

    gross   = (exit_price - entry) * qty
    charges = _trade_charges(entry, exit_price, qty)
    net     = round(gross - charges, 2)
    journal.update_outcome(oid, exit_price, net, exit_reason=reason)
    risk_manager.record_trade_pnl(net)
    today = risk_manager.get_today_pnl()
    alerts.send_alert(
        f"Swing exit [{reason}]: {symbol}",
        f"Exit ₹{exit_price:.2f} | held {_swing_days_held(trade)}d | P&L {_pnl_str(gross, charges)}",
        severity="INFO", pnl_today=today.get("realized_pnl"),
    )
    logger.info("Swing exit %s @ ₹%.2f | %s | P&L %s",
                symbol, exit_price, reason, _pnl_str(gross, charges))


def _manage_swing_positions() -> None:
    """Once-daily: exit any open swing position that hit its stop or target
    (checked bar-by-bar on daily candles since entry), or that has reached the
    max-hold limit. The GTT enforces stop/target live; this also books it in the
    journal (and is the full exit path in DRY_RUN)."""
    for trade in journal.get_open_trades():
        symbol = trade["symbol"]
        entry  = float(trade.get("entry_price") or 0)
        stop   = float(trade.get("stop_loss") or 0)
        target = float(trade.get("target") or 0)
        qty    = int(trade.get("quantity") or 0)
        if entry <= 0 or qty <= 0 or stop <= 0:
            continue

        exit_price = None
        reason = None
        try:
            e = datetime.fromisoformat(trade.get("timestamp", ""))
            if e.tzinfo is None:
                e = e.replace(tzinfo=IST)
            df = market_data.fetch_candles(symbol, interval=config.SWING_CANDLE_INTERVAL,
                                           days=config.SWING_LOOKBACK_DAYS)
            if df is not None and len(df):
                if getattr(df.index, "tz", None) is None:
                    df = df.tz_localize(IST)
                for ts, b in df[df.index > e].iterrows():   # bars AFTER entry day
                    lo, hi = float(b["Low"]), float(b["High"])
                    if lo <= stop:                  # ties → stop (conservative)
                        exit_price, reason = stop, "sl_hit"
                        break
                    if target > 0 and hi >= target:
                        exit_price, reason = target, "target_hit"
                        break
        except Exception as exc:
            logger.warning("Swing manage check failed for %s: %s", symbol, exc)

        if exit_price is None:
            max_cal = int(config.SWING_MAX_HOLD_DAYS * 1.4)   # ~10 trading ≈ 14 calendar days
            if _swing_days_held(trade) >= max_cal:
                ltp = _swing_ltp(symbol) or entry
                exit_price, reason = ltp, f"max_hold_{config.SWING_MAX_HOLD_DAYS}d"

        if exit_price is not None:
            _swing_exit(trade, round(exit_price, 2), reason)


def _place_swing_entry(candidate: dict, capital: float) -> bool:
    """Enter one swing position: size by risk, CNC market buy, then a persistent
    OCO GTT (stop + target). Journals it. Returns True if a position was opened."""
    symbol = candidate["symbol"]
    close  = float(candidate["close"])
    stop   = float(candidate["stop_loss"])
    if close <= 0 or stop <= 0 or stop >= close:
        return False

    # Size: risk SWING_RISK_PCT of capital, capped so we can still hold MAX_POSITIONS
    risk_per_share = close - stop
    qty = int((capital * config.SWING_RISK_PCT) / risk_per_share)
    qty = min(qty, int((capital / config.SWING_MAX_POSITIONS) // close))
    if qty <= 0:
        logger.info("Swing: position too small for %s — skipping", symbol)
        return False

    try:
        oid = _kite.place_order(symbol=symbol, exchange="NSE", action="BUY",
                                quantity=qty, order_type="MARKET", price=None,
                                trade_type="delivery")
    except Exception as exc:
        logger.error("Swing entry order failed for %s: %s", symbol, exc)
        return False
    fill = _wait_for_fill(oid)
    if fill is None:
        alerts.send_alert(f"Swing entry unfilled: {symbol}", f"order {oid} — not journaled",
                          severity="WARNING")
        return False

    # Recompute stop/target from the ACTUAL fill (5% stop, +2R target)
    fill_stop   = round(fill * (1 - config.SWING_STOP_PCT), 2)
    R           = fill - fill_stop
    fill_target = round(fill + config.SWING_TARGET_RR * R, 2)

    gtt_id = ""
    try:
        gtt_id = _kite.place_gtt_oco(symbol, "NSE", qty, last_price=fill,
                                     stop_trigger=fill_stop, target_trigger=fill_target)
    except Exception as exc:
        logger.critical("Swing GTT bracket FAILED for %s — closing position: %s", symbol, exc)
        if not config.DRY_RUN:
            try:
                _kite.place_order(symbol=symbol, exchange="NSE", action="SELL",
                                  quantity=qty, order_type="MARKET", price=None,
                                  trade_type="delivery")
            except Exception as ce:
                logger.critical("Emergency close after GTT failure also failed: %s", ce)
        return False

    journal.log_trade({
        "symbol": symbol, "action": "buy", "quantity": qty, "price": fill,
        "stop_loss": fill_stop, "target": fill_target, "trade_type": "delivery",
        "reasoning": f"Swing oversold: RSI={candidate.get('rsi')} BB-lower hit, "
                     f"vol={candidate.get('volume_ratio')}x",
        "confidence": 0.0, "kite_order_id": oid, "kite_sl_order_id": gtt_id,
        "atr": candidate.get("atr"), "strategy_type": "swing",
    })
    est = _trade_charges(fill, fill_target, qty)
    alerts.send_alert(
        f"Swing BUY: {symbol}",
        f"Qty {qty} @ ₹{fill:.2f} | stop ₹{fill_stop} | target ₹{fill_target} "
        f"(+{config.SWING_TARGET_RR}R) | GTT set | est. charges ₹{est:.2f}",
        severity="INFO",
    )
    logger.info("Swing entry %s x%d @ ₹%.2f stop=%.2f target=%.2f gtt=%s",
                symbol, qty, fill, fill_stop, fill_target, gtt_id)
    return True


def _job_swing_cycle() -> None:
    """Once-a-day swing routine (≈15:20 IST): manage open positions, then scan
    for oversold setups and open new delivery positions with GTT brackets."""
    now = datetime.now(IST)
    if not market_data.is_market_open_today():
        logger.info("Swing: market holiday — skipping")
        return
    if alerts.is_paused():
        logger.info("Swing: PAUSED via Telegram — skipping")
        return

    logger.info("=== Swing cycle start: %s ===", now.strftime("%H:%M IST"))
    _save_bot_state(last_cycle_ist=now.isoformat())

    # 1. Manage / exit existing holds first (frees slots + capital)
    _manage_swing_positions()

    # 2. Capital + portfolio caps
    try:
        capital = risk_manager.compute_current_capital(_kite)
    except Exception:
        capital = config.DRY_RUN_CAPITAL if config.DRY_RUN else config.INITIAL_CAPITAL

    open_trades = journal.get_open_trades()
    held = {t["symbol"] for t in open_trades}
    slots = config.SWING_MAX_POSITIONS - len(open_trades)

    # 3. Scan the BROAD liquid universe (Nifty 500) for oversold daily setups
    universe = market_scanner.get_swing_universe()
    candidates = market_data.scan_swing(universe, top_n=10)

    # 4. Open new positions (respect slots, no duplicates, sector cap across the book)
    opened = 0
    if slots <= 0:
        logger.info("Swing: at max positions (%d/%d) — managing only",
                    len(open_trades), config.SWING_MAX_POSITIONS)
    else:
        for c in candidates:
            if opened >= slots:
                break
            sym = c["symbol"]
            if sym in held:
                continue
            sector = config.SECTOR_MAP.get(sym)
            if sector:
                sec_held = sum(1 for t in open_trades if config.SECTOR_MAP.get(t["symbol"]) == sector)
                if sec_held >= config.MAX_POSITIONS_PER_SECTOR:
                    logger.info("Swing: sector cap (%s) — skipping %s", sector, sym)
                    continue
            if _place_swing_entry(c, capital):
                opened += 1
                held.add(sym)

    # 5. ALWAYS send a daily summary (both channels) — so quiet days aren't silent
    #    and you always know the bot ran and what it saw.
    _swing_daily_summary(len(universe), len(candidates), opened, journal.get_open_trades())
    logger.info("=== Swing cycle done: %d new position(s), %d held ===",
                opened, len(journal.get_open_trades()))


def _swing_daily_summary(scanned: int, n_candidates: int, opened: int,
                         open_trades: list[dict]) -> None:
    """Once-daily 'the bot ran' summary on both channels — the heartbeat that
    tells you it's alive even on the (common) days it buys nothing."""
    pos_lines = []
    total_unreal = 0.0
    for t in open_trades:
        sym = t["symbol"]
        e   = float(t.get("entry_price") or 0)
        q   = int(t.get("quantity") or 0)
        ltp = _swing_ltp(sym) or e
        u   = (ltp - e) * q
        total_unreal += u
        pos_lines.append(f"  {sym}: {q}@₹{e:.0f} → ₹{ltp:.0f} ({u:+.0f}, {_swing_days_held(t)}d)")
    realized = risk_manager.get_today_pnl().get("realized_pnl", 0.0)
    detail = (
        f"Scanned {scanned} stocks → {n_candidates} oversold setup(s)\n"
        f"New buys today: {opened}\n"
        f"Open positions: {len(open_trades)}\n"
        + (("\n".join(pos_lines) + "\n") if pos_lines else "")
        + f"Unrealised P&L: ₹{total_unreal:+,.0f}\n"
        f"Realised today: ₹{realized:+,.0f}"
    )
    try:
        alerts.send_alert(
            f"📊 Swing bot ran — {len(open_trades)} held, {opened} new",
            detail, severity="INFO", pnl_today=realized,
        )
    except Exception as exc:
        logger.warning("Swing daily summary alert failed: %s", exc)


# ---------------------------------------------------------------------------
# Graceful shutdown
# ---------------------------------------------------------------------------

def _handle_shutdown(signum, frame) -> None:
    if config.DRY_RUN:
        logger.info("Shutdown signal received — DRY RUN, positions preserved in journal")
    else:
        logger.info("Shutdown signal received — closing all intraday positions")
        try:
            risk_manager.auto_squareoff_all(_kite)
        except Exception as exc:
            logger.error("Shutdown squareoff failed: %s", exc)
    if _scheduler and _scheduler.running:
        _scheduler.shutdown(wait=False)
    _release_pid_lock()
    logger.info("Bot shut down cleanly")
    sys.exit(0)




# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _validate_startup() -> None:
    """
    Pre-flight checks. Exits immediately if critical config is missing.
    Runs before Kite authentication so problems surface as early as possible.
    """
    import os

    # 1. Anthropic API key — without this Claude cannot make any decisions
    if not os.environ.get("ANTHROPIC_API_KEY"):
        logger.critical("ANTHROPIC_API_KEY is not set. Add it to your .env file. Exiting.")
        sys.exit(1)

    # 2. Telegram token — optional, but warn clearly
    if not os.environ.get("TELEGRAM_BOT_TOKEN"):
        logger.warning("TELEGRAM_BOT_TOKEN not set — Telegram alerts will be silently disabled")

    # 3. Verify Claude API is reachable with a tiny test call (cheap: max_tokens=1)
    try:
        from anthropic import Anthropic
        _test_client = Anthropic()
        _test_client.messages.create(
            model=config.CLAUDE_ROUTINE_MODEL,
            max_tokens=1,
            messages=[{"role": "user", "content": "ping"}],
        )
        logger.info("Claude API reachable ✓ (model: %s)", config.CLAUDE_ROUTINE_MODEL)
    except Exception as exc:
        logger.critical("Claude API test failed: %s — check ANTHROPIC_API_KEY and network. Exiting.", exc)
        sys.exit(1)

    # 4. DRY_RUN banner — make the mode impossible to miss in the logs
    separator = "=" * 65
    if config.DRY_RUN:
        logger.warning(separator)
        logger.warning("  DRY RUN MODE  —  No real orders will be placed")
        logger.warning("  All trades are simulated at live market prices")
        logger.warning("  Set DRY_RUN = False in config.py to go live")
        logger.warning(separator)
    else:
        logger.warning(separator)
        logger.warning("  LIVE TRADING MODE  —  Real orders WILL be placed")
        logger.warning("  Capital: fetched from Kite at runtime")
        logger.warning("  Daily loss limit: %.0f%% of capital", config.AGENT_RISK_PARAMS["daily_loss_limit_pct"] * 100)
        logger.warning(separator)


def main() -> None:
    global _kite, _scheduler

    _setup_logging()
    logger.info("Trading Bot starting up")
    _acquire_pid_lock()
    _validate_startup()

    # Initialise DB tables
    journal.init_db()
    risk_manager.init_risk_db()
    market_scanner.init_scanner_db()
    market_scanner.bootstrap_universe_seed()

    # Connect to Kite
    _kite = KiteClient()

    # Authenticate with Kite — send login URL first, wait for user, then proceed
    logger.info("Checking Kite authentication...")
    if _kite.is_authenticated():
        logger.info("Kite already authenticated ✓")
    else:
        logger.info("Kite not authenticated — sending login URL and waiting")
        authenticated = False
        for attempt in range(1, 4):
            logger.info("Kite login attempt %d/3", attempt)
            success = _kite.login_and_wait(timeout_seconds=600)
            if success:
                authenticated = True
                break
            logger.warning("Login attempt %d failed — waiting 10s before retry", attempt)
            time.sleep(10)
        if not authenticated:
            logger.critical("Kite authentication failed after 3 attempts — exiting")
            alerts.send_alert("Kite login failed", "3 login attempts timed out", severity="CRITICAL")
            sys.exit(1)
        logger.info("Kite authenticated successfully ✓")

    # Discover available MCP tools — logged at INFO so we can see what Kite exposes
    _kite.list_available_tools()

    # Apply parameter overrides saved by the Telegram agent in previous sessions
    _load_runtime_overrides()

    # Register Telegram agentic assistant (owner-only chat with tool access)
    alerts.register_nlp_handler(telegram_agent.handle_message)

    # Register Kite client with market_data and load instrument token cache.
    # cache_only=True: if today's disk cache exists, use it; if stale (e.g. bot started
    # overnight), skip the 55 search_instruments calls — morning reset will refresh at 9:10am.
    market_data.set_kite_client(_kite)
    try:
        _kite.load_instruments("NSE", cache_only=True)
    except Exception as exc:
        logger.warning("Instrument token load failed — candles will use yfinance: %s", exc)

    # Run startup recovery
    try:
        _run_recovery()
    except Exception as exc:
        tb = traceback.format_exc()
        logger.critical("Recovery sequence crashed: %s\n%s", exc, tb)
        alerts.send_alert(
            "Bot startup crash",
            f"{type(exc).__name__}: {exc}\n{tb[-300:]}",
            severity="CRITICAL",
        )

    # Register signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, _handle_shutdown)
    signal.signal(signal.SIGTERM, _handle_shutdown)

    # Build scheduler — max_workers=1 ensures jobs never run concurrently,
    # preventing race conditions like double-buy when catch-up + regular cycle overlap.
    _scheduler = BlockingScheduler(
        timezone="Asia/Kolkata",
        executors={"default": APSThreadPoolExecutor(max_workers=1)},
    )

    # Morning briefing — 9:00am Mon–Fri (before market open)
    _scheduler.add_job(
        _job_morning_briefing,
        CronTrigger(day_of_week="mon-fri", hour=9, minute=0, timezone="Asia/Kolkata"),
        id="morning_briefing",
        name="Morning Briefing",
    )

    # Morning reset — 9:10am Mon–Fri
    _scheduler.add_job(
        _job_morning_reset,
        CronTrigger(day_of_week="mon-fri", hour=9, minute=10, timezone="Asia/Kolkata"),
        id="morning_reset",
        name="Morning Reset",
    )

    # Heartbeat — every 10 min Mon–Fri during market hours
    _scheduler.add_job(
        _job_heartbeat,
        CronTrigger(day_of_week="mon-fri", hour="9-15", minute="*/10", timezone="Asia/Kolkata"),
        id="heartbeat",
        name="Heartbeat",
    )

    if config.SWING_MODE:
        # Swing: ONE cycle a day near close — manage holds, then scan + enter.
        # No 5-min loop, no 3pm squareoff (positions are held for days).
        _scheduler.add_job(
            _job_swing_cycle,
            CronTrigger(day_of_week="mon-fri", hour=config.SWING_SCAN_HOUR,
                        minute=config.SWING_SCAN_MINUTE, timezone="Asia/Kolkata"),
            id="swing_cycle",
            name="Swing Cycle",
        )
        logger.info("SWING MODE — daily cycle at %02d:%02d IST (no intraday loop/squareoff)",
                    config.SWING_SCAN_HOUR, config.SWING_SCAN_MINUTE)
    else:
        # Intraday: every 5 min from 9:15 to 14:55, then 3pm squareoff.
        _scheduler.add_job(
            _job_agent_cycle,
            CronTrigger(day_of_week="mon-fri", hour="9-14", minute="*/5",
                        timezone="Asia/Kolkata"),
            id="agent_cycle", name="Agent Cycle",
        )
        _scheduler.add_job(
            _job_squareoff,
            CronTrigger(day_of_week="mon-fri", hour=15, minute=0, timezone="Asia/Kolkata"),
            id="squareoff", name="3PM Squareoff",
        )

    # 3:30pm daily summary
    _scheduler.add_job(
        _job_daily_summary,
        CronTrigger(day_of_week="mon-fri", hour=15, minute=30, timezone="Asia/Kolkata"),
        id="daily_summary",
        name="Daily Summary",
    )

    # 3:35pm market scan — top gainers + most active, saved to watchlist DB
    _scheduler.add_job(
        _job_market_scan,
        CronTrigger(day_of_week="mon-fri", hour=15, minute=35, timezone="Asia/Kolkata"),
        id="market_scan",
        name="Market Scan",
    )

    # 4:00pm post-market learning
    _scheduler.add_job(
        _job_daily_learning,
        CronTrigger(day_of_week="mon-fri", hour=16, minute=0, timezone="Asia/Kolkata"),
        id="daily_learning",
        name="Daily Learning",
    )
    _scheduler.add_job(
        _job_weekly_profile_update,
        CronTrigger(day_of_week="sun", hour=20, minute=0, timezone="Asia/Kolkata"),
        id="weekly_profile_update",
        name="Weekly Profile Update",
    )

    # Sun 8:30pm — universe cleanup: probation losers, remove stale entries
    _scheduler.add_job(
        _job_universe_cleanup,
        CronTrigger(day_of_week="sun", hour=20, minute=30, timezone="Asia/Kolkata"),
        id="universe_cleanup",
        name="Universe Cleanup",
    )

    # If restarting within market hours, queue a catch-up cycle as the very first job.
    # This runs inside the scheduler so it doesn't block startup or race with the squareoff job.
    _maybe_schedule_immediate_cycle()

    logger.info("Scheduler configured — starting (all times IST)")
    logger.info("Market hours: %s – %s, Mon–Fri", config.MARKET_OPEN, config.MARKET_CLOSE)

    try:
        _scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        _handle_shutdown(None, None)
    except Exception as exc:
        tb = traceback.format_exc()
        logger.critical("Scheduler crashed: %s\n%s", exc, tb)
        alerts.send_alert(
            "Bot crash — scheduler stopped",
            f"{type(exc).__name__}: {exc}\n{tb[-300:]}",
            severity="CRITICAL",
        )
        # Attempt one restart — exit with non-zero so pm2 / supervisor restarts
        sys.exit(1)


def run_swing_once() -> None:
    """
    Run ONE swing cycle, then exit. This is the once-a-day entry point for a
    scheduled trigger (launchd/cron) — no always-on daemon, no keep-alive needed,
    because the GTT stops live on the exchange between runs.

    DRY_RUN: fully unattended — prices come from yfinance, orders are simulated,
             no Kite login required.
    LIVE:    performs the once-daily Kite login first (the one unavoidable manual
             step — Zerodha requires a fresh login each day).
    """
    global _kite
    _setup_logging()
    logger.info("================ SWING ONE-SHOT RUN ================")
    _acquire_pid_lock()
    try:
        journal.init_db()
        risk_manager.init_risk_db()
        market_scanner.init_scanner_db()
        market_scanner.bootstrap_universe_seed()
        _load_runtime_overrides()

        _kite = KiteClient()
        if config.DRY_RUN:
            # Skip Kite auth and the slow MCP quote path — yfinance covers it.
            _kite.get_quote = lambda *a, **k: {}   # type: ignore[assignment]
            logger.info("DRY_RUN — running unattended on yfinance data (no Kite login)")
        else:
            if not _kite.is_authenticated():
                logger.info("LIVE — Kite login required (daily)")
                if not _kite.login_and_wait(timeout_seconds=600):
                    logger.critical("Kite login failed — aborting swing run")
                    return
            alerts.register_nlp_handler(telegram_agent.handle_message)
        market_data.set_kite_client(_kite)

        _job_swing_cycle()
        _job_daily_summary()
    except Exception as exc:
        logger.critical("Swing one-shot crashed: %s\n%s", exc, traceback.format_exc())
        alerts.send_alert("Swing run crashed", f"{type(exc).__name__}: {exc}", severity="CRITICAL")
    finally:
        _release_pid_lock()
        # Wait for the daily summary + any trade alerts to actually send (Telegram
        # + email) before the process exits — otherwise the daemon sender thread
        # is killed mid-send and you get no notification.
        alerts.flush(timeout=30)
        logger.info("================ SWING ONE-SHOT DONE ================")


def run_swing_check() -> None:
    """
    Intraday position monitor — runs every few hours during market hours.
    Only manages open positions (stop/target/max-hold); does NOT scan for new entries.
    Safe to call multiple times a day.
    """
    global _kite
    _setup_logging()
    logger.info("===== SWING POSITION CHECK =====")
    _acquire_pid_lock()
    try:
        journal.init_db()
        risk_manager.init_risk_db()
        _load_runtime_overrides()

        _kite = KiteClient()
        if config.DRY_RUN:
            _kite.get_quote = lambda *a, **k: {}
        else:
            if not _kite.is_authenticated():
                logger.warning("Kite not authenticated — skipping position check")
                return

        market_data.set_kite_client(_kite)

        open_trades = journal.get_open_trades()
        if not open_trades:
            logger.info("Swing check: no open positions")
            return

        logger.info("Swing check: monitoring %d open position(s)", len(open_trades))
        _manage_swing_positions()
    except Exception as exc:
        logger.critical("Swing check crashed: %s", exc)
    finally:
        _release_pid_lock()
        time.sleep(2)
        logger.info("===== SWING POSITION CHECK DONE =====")


if __name__ == "__main__":
    if "swing-once" in sys.argv:
        run_swing_once()
    elif "swing-check" in sys.argv:
        run_swing_check()
    else:
        main()
