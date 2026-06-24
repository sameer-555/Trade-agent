"""
risk_manager.py — Dynamic risk scaling, daily P&L tracking, and hard-limit enforcement.

All monetary limits are derived from the *live* portfolio value fetched from Kite,
not a static config constant.
"""

import sqlite3
import logging
from datetime import datetime, date
from typing import Optional
from zoneinfo import ZoneInfo

import config

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

_conn: Optional[sqlite3.Connection] = None


def _get_conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = sqlite3.connect(config.DB_FILE, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.execute("PRAGMA busy_timeout=5000")
        _conn.execute("PRAGMA synchronous=NORMAL")
        _conn.execute("PRAGMA cache_size=-32000")
        _conn.execute("PRAGMA temp_store=MEMORY")
    return _conn


def init_risk_db() -> None:
    """Create the daily_pnl table if absent."""
    with _get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS daily_pnl (
                date           TEXT PRIMARY KEY,
                realized_pnl   REAL DEFAULT 0.0,
                unrealized_pnl REAL DEFAULT 0.0,
                trades_count   INTEGER DEFAULT 0,
                halted         INTEGER DEFAULT 0
            )
        """)
        conn.commit()
    logger.info("Risk DB initialised")


def _ensure_today_row(today_str: str) -> None:
    with _get_conn() as conn:
        conn.execute("""
            INSERT OR IGNORE INTO daily_pnl (date) VALUES (:d)
        """, {"d": today_str})
        conn.commit()


# ---------------------------------------------------------------------------
# Capital helpers
# ---------------------------------------------------------------------------

def compute_current_capital(kite_client) -> float:
    """
    Fetch live portfolio value from Kite.
    In DRY_RUN mode returns DRY_RUN_CAPITAL exactly — never mixed with real account balance.
    Falls back to INITIAL_CAPITAL if Kite is unavailable.
    """
    if config.DRY_RUN:
        return config.DRY_RUN_CAPITAL
    try:
        margins = kite_client.get_margins()
        equity = margins.get("equity", {})
        net = float(equity.get("net", 0.0))
        if net > 0:
            return net
    except Exception as exc:
        logger.warning("Could not fetch capital from Kite: %s — using INITIAL_CAPITAL", exc)
    return config.INITIAL_CAPITAL


def compute_daily_limits(current_capital: float) -> dict:
    """Return monetary limits derived from current capital and AGENT_RISK_PARAMS."""
    params = config.AGENT_RISK_PARAMS
    return {
        "daily_loss_limit": current_capital * params["daily_loss_limit_pct"],
        "max_position_size": current_capital * params["position_size_pct"],
        "per_trade_stop_loss": current_capital * params["per_trade_stop_loss_pct"],
        "max_open_positions": params["max_open_positions"],
        "current_capital": current_capital,
    }


# ---------------------------------------------------------------------------
# Daily tracking
# ---------------------------------------------------------------------------

def reset_daily() -> None:
    """Called at 9:10am IST — inserts today's row (keeps yesterday intact)."""
    today_str = datetime.now(IST).date().isoformat()
    _ensure_today_row(today_str)
    # Reset halted flag in case previous day ended halted
    with _get_conn() as conn:
        conn.execute("""
            UPDATE daily_pnl SET halted = 0 WHERE date = :d
        """, {"d": today_str})
        conn.commit()
    logger.info("Daily P&L reset for %s", today_str)


def record_trade_pnl(pnl: float) -> None:
    """Accumulate realised P&L and increment trade count for today."""
    today_str = datetime.now(IST).date().isoformat()
    _ensure_today_row(today_str)
    with _get_conn() as conn:
        conn.execute("""
            UPDATE daily_pnl
            SET realized_pnl = realized_pnl + :pnl,
                trades_count  = trades_count + 1
            WHERE date = :d
        """, {"pnl": pnl, "d": today_str})
        conn.commit()
    logger.info("Recorded trade P&L: ₹%.2f (today)", pnl)


def update_unrealized_pnl(unrealized: float) -> None:
    """Update the unrealised P&L snapshot for today."""
    today_str = datetime.now(IST).date().isoformat()
    _ensure_today_row(today_str)
    with _get_conn() as conn:
        conn.execute("""
            UPDATE daily_pnl SET unrealized_pnl = :u WHERE date = :d
        """, {"u": unrealized, "d": today_str})
        conn.commit()


def get_today_pnl() -> dict:
    """Return today's P&L row as a dict."""
    today_str = datetime.now(IST).date().isoformat()
    _ensure_today_row(today_str)
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM daily_pnl WHERE date = :d", {"d": today_str}
        ).fetchone()
    return dict(row) if row else {"realized_pnl": 0.0, "halted": 0, "trades_count": 0}


def _breaches_daily_limit(realized: float, unrealized: float, loss_limit: float) -> bool:
    """
    True if today's losses breach the daily limit. Counts unrealized LOSSES
    (never unrealized profit — that would mask realized losses). Without this,
    4-6 open positions can bleed far past the daily limit before a single stop
    actually fills.
    """
    return (realized + min(0.0, unrealized)) <= -abs(loss_limit)


def check_limits(current_capital: float) -> bool:
    """
    Return True if trading is still allowed today.
    Returns False (and sets halted flag) if the daily loss limit is breached
    OR the rolling weekly drawdown circuit breaker has tripped.
    """
    row = get_today_pnl()
    if row.get("halted"):
        logger.warning("Trading halted (daily loss limit was hit earlier today)")
        return False

    params = config.AGENT_RISK_PARAMS
    loss_limit = current_capital * params["daily_loss_limit_pct"]
    realized = row.get("realized_pnl", 0.0)

    unrealized = row.get("unrealized_pnl", 0.0) or 0.0
    effective = realized + min(0.0, unrealized)

    if _breaches_daily_limit(realized, unrealized, loss_limit):
        _halt_today()
        logger.critical(
            "Daily loss limit breached: realized ₹%.2f + unrealized ₹%.2f = ₹%.2f <= -₹%.2f",
            realized, min(0.0, unrealized), effective, loss_limit,
        )
        return False

    # Weekly drawdown circuit breaker
    if _is_weekly_drawdown_paused(current_capital):
        return False

    return True


def _is_weekly_drawdown_paused(current_capital: float) -> bool:
    """
    Trip if the sum of last WEEKLY_DRAWDOWN_LOOKBACK trading days' realized P&L
    is worse than -WEEKLY_DRAWDOWN_LIMIT_PCT × capital, OR if a previous trip
    is still within its WEEKLY_DRAWDOWN_PAUSE_DAYS cooldown.
    """
    from datetime import timedelta

    today = datetime.now(IST).date()
    pause_cutoff = (today - timedelta(days=config.WEEKLY_DRAWDOWN_PAUSE_DAYS)).isoformat()
    lookback_cutoff = (today - timedelta(days=config.WEEKLY_DRAWDOWN_LOOKBACK * 2)).isoformat()
    # × 2 to span weekends; we'll then take the last N trading days from rows

    with _get_conn() as conn:
        # Check for an active pause from a previous trip
        active_pause = conn.execute("""
            SELECT date FROM daily_pnl
            WHERE date >= :cutoff AND halted = 2
            ORDER BY date DESC LIMIT 1
        """, {"cutoff": pause_cutoff}).fetchone()
        if active_pause:
            logger.warning(
                "Weekly drawdown pause active (triggered %s) — %d-day cooldown",
                active_pause["date"], config.WEEKLY_DRAWDOWN_PAUSE_DAYS,
            )
            return True

        # Compute last N trading days' net P&L
        rows = conn.execute("""
            SELECT date, realized_pnl FROM daily_pnl
            WHERE date >= :cutoff AND date < :today
              AND trades_count > 0
            ORDER BY date DESC LIMIT :n
        """, {
            "cutoff": lookback_cutoff,
            "today": today.isoformat(),
            "n": config.WEEKLY_DRAWDOWN_LOOKBACK,
        }).fetchall()

    if len(rows) < config.WEEKLY_DRAWDOWN_LOOKBACK:
        return False  # not enough history to judge

    rolling_pnl = sum(r["realized_pnl"] for r in rows)
    limit = current_capital * config.WEEKLY_DRAWDOWN_LIMIT_PCT

    if rolling_pnl <= -abs(limit):
        # Trip the circuit breaker — mark TODAY as halted=2 (weekly pause)
        # so the cooldown window starts from today.
        today_str = today.isoformat()
        _ensure_today_row(today_str)
        with _get_conn() as conn:
            conn.execute(
                "UPDATE daily_pnl SET halted = 2 WHERE date = :d", {"d": today_str}
            )
            conn.commit()
        logger.critical(
            "WEEKLY DRAWDOWN CIRCUIT: %d-day P&L ₹%.0f <= -₹%.0f (%.1f%% of capital) — "
            "pausing for %d days",
            config.WEEKLY_DRAWDOWN_LOOKBACK, rolling_pnl, limit,
            config.WEEKLY_DRAWDOWN_LIMIT_PCT * 100, config.WEEKLY_DRAWDOWN_PAUSE_DAYS,
        )
        return True

    return False


def _halt_today() -> None:
    today_str = datetime.now(IST).date().isoformat()
    with _get_conn() as conn:
        conn.execute(
            "UPDATE daily_pnl SET halted = 1 WHERE date = :d", {"d": today_str}
        )
        conn.commit()


# ---------------------------------------------------------------------------
# Trade cost calculation (Zerodha NSE intraday)
# ---------------------------------------------------------------------------

def compute_trade_charges(entry_price: float, exit_price: float, quantity: int) -> float:
    """
    Calculate total Zerodha round-trip charges for an NSE intraday trade.

    Components:
      Brokerage    ₹20 or 0.03% per leg (whichever is lower)
      STT          0.025% of sell-side value (intraday equity)
      Exchange     NSE 0.00297% of total turnover (both legs)
      GST          18% on (brokerage + exchange charges)
      SEBI         ₹10 per crore = 0.0001% of turnover
      Stamp duty   0.003% of buy-side value
    """
    buy_value  = entry_price * quantity
    sell_value = exit_price  * quantity
    turnover   = buy_value + sell_value

    brokerage  = min(buy_value  * 0.0003, 20.0) + min(sell_value * 0.0003, 20.0)
    stt        = sell_value * 0.00025           # sell side only, intraday equity
    etc        = turnover   * 0.0000297         # NSE exchange transaction charges
    gst        = (brokerage + etc) * 0.18       # 18% on brokerage + exchange charges
    sebi       = turnover   * 0.000001          # ₹10 per crore
    stamp      = buy_value  * 0.00003           # buy side only

    return round(brokerage + stt + etc + gst + sebi + stamp, 2)


# ---------------------------------------------------------------------------
# Square-off
# ---------------------------------------------------------------------------

def auto_squareoff_all(kite_client) -> None:
    """
    Close all open BOT positions via Kite MCP.
    Scope: only MIS (intraday) positions whose symbol has an open journal trade —
    never touches CNC holdings or manual positions in the same account.
    Cancels pending SL-M orders first to prevent double-exit (accidental shorts).
    Called when daily loss limit is hit or at 3:00pm squareoff time.
    """
    import journal  # local import — avoids any module-load ordering issues

    logger.warning("Auto-squareoff: closing all open bot (MIS + journaled) positions")
    try:
        bot_symbols = {t["symbol"] for t in journal.get_open_trades()}
        # Build map of symbol → SL order_id for all active SL/SL-M orders
        orders = kite_client.get_orders()
        active_sl_by_symbol: dict[str, str] = {}
        for order in orders:
            if (
                order.get("order_type") in ("SL-M", "SL")
                and order.get("status") not in ("CANCELLED", "REJECTED", "COMPLETE")
            ):
                sym = order.get("tradingsymbol", "")
                if sym:
                    active_sl_by_symbol[sym] = order["order_id"]

        portfolio = kite_client.get_portfolio()
        positions = portfolio.get("net", [])
        for pos in positions:
            symbol = pos.get("tradingsymbol", "")
            qty = pos.get("quantity", 0)
            if qty == 0:
                continue
            product = (pos.get("product") or "").upper()
            if product and product != "MIS":
                logger.info("Squareoff: skipping %s — product %s is not intraday", symbol, product)
                continue
            if symbol not in bot_symbols:
                logger.warning(
                    "Squareoff: skipping %s — no open journal trade (not a bot position)", symbol
                )
                continue

            # Cancel SL first to avoid double-exit
            if symbol in active_sl_by_symbol:
                try:
                    kite_client.cancel_order(active_sl_by_symbol[symbol])
                    logger.info("Squareoff: cancelled SL order for %s", symbol)
                except Exception as exc:
                    logger.error("Squareoff: failed to cancel SL for %s: %s", symbol, exc)

            action = "SELL" if qty > 0 else "BUY"
            abs_qty = abs(qty)
            logger.info("Squareoff: %s %s x%d", action, symbol, abs_qty)
            try:
                kite_client.place_order(
                    symbol=symbol,
                    exchange=pos.get("exchange", "NSE"),
                    action=action,
                    quantity=abs_qty,
                    order_type="MARKET",
                    price=None,
                    trade_type="intraday",
                )
            except Exception as exc:
                logger.error("Squareoff order failed for %s: %s", symbol, exc)
    except Exception as exc:
        logger.error("auto_squareoff_all failed: %s", exc)


# ---------------------------------------------------------------------------
# Risk param updates from Claude
# ---------------------------------------------------------------------------

def apply_risk_param_changes(changes: dict) -> dict:
    """
    Validate and apply Claude's risk parameter changes.
    Silently clamps to HARD_LIMITS; never raises.
    Returns the actually-applied values.
    """
    applied = {}
    limits = config.HARD_LIMITS
    params = config.AGENT_RISK_PARAMS

    field_bounds: dict[str, tuple] = {
        "daily_loss_limit_pct": (
            limits["daily_loss_limit_pct_min"],
            limits["daily_loss_limit_pct_max"],
        ),
        "position_size_pct": (
            limits["position_size_pct_min"],
            limits["position_size_pct_max"],
        ),
        "per_trade_stop_loss_pct": (
            limits["per_trade_stop_loss_pct_min"],
            limits["per_trade_stop_loss_pct_max"],
        ),
        "max_open_positions": (
            limits["max_open_positions_min"],
            limits["max_open_positions_max"],
        ),
    }

    for field, (lo, hi) in field_bounds.items():
        if field not in changes:
            continue
        raw = changes[field]
        clamped = max(lo, min(hi, raw))
        if clamped != raw:
            logger.warning(
                "Risk param %s clamped: requested %.4f → applied %.4f (bounds [%.4f, %.4f])",
                field, raw, clamped, lo, hi,
            )
        params[field] = clamped
        applied[field] = clamped

    if applied:
        logger.info("Risk params updated: %s", applied)
    return applied
