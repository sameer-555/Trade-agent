"""
journal.py — SQLite-backed trading journal.
Stores every trade decision, Kite order IDs, and post-trade outcomes.
"""

import sqlite3
import logging
from datetime import datetime, date
from typing import Any, Optional
from zoneinfo import ZoneInfo

import config

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")

# Single persistent connection — avoids re-opening and re-running pragmas on
# every query. SQLite's default "serialized" threading mode makes this safe
# across threads with check_same_thread=False.
_conn: Optional[sqlite3.Connection] = None


def _get_conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = sqlite3.connect(config.DB_FILE, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL")    # concurrent readers + writer
        _conn.execute("PRAGMA busy_timeout=5000")   # wait instead of erroring if another conn holds the lock
        _conn.execute("PRAGMA synchronous=NORMAL")  # safe with WAL, 2× faster writes
        _conn.execute("PRAGMA cache_size=-32000")   # 32 MB page cache in RAM
        _conn.execute("PRAGMA temp_store=MEMORY")   # temp tables in RAM
    return _conn


def _migrate_db(conn: sqlite3.Connection) -> None:
    """Add new columns to existing DB without data loss."""
    existing = {row[1] for row in conn.execute("PRAGMA table_info(trades)").fetchall()}
    migrations = {
        "current_sl_price": "ALTER TABLE trades ADD COLUMN current_sl_price REAL",
        "partial_booked":   "ALTER TABLE trades ADD COLUMN partial_booked INTEGER DEFAULT 0",
        "entry_signals":    "ALTER TABLE trades ADD COLUMN entry_signals TEXT",
        "partial_pnl":      "ALTER TABLE trades ADD COLUMN partial_pnl REAL DEFAULT 0",
        "atr":              "ALTER TABLE trades ADD COLUMN atr REAL",
        "strategy_type":    "ALTER TABLE trades ADD COLUMN strategy_type TEXT DEFAULT 'mr'",
        # Instrumentation (2026-06-12) — exit autopsy + R-multiple expectancy
        "exit_reason":      "ALTER TABLE trades ADD COLUMN exit_reason TEXT",
        "initial_risk":     "ALTER TABLE trades ADD COLUMN initial_risk REAL",   # ₹ at stop when entered
        "mfe_price":        "ALTER TABLE trades ADD COLUMN mfe_price REAL",      # max favorable excursion
        "mae_price":        "ALTER TABLE trades ADD COLUMN mae_price REAL",      # max adverse excursion
    }
    for col, sql in migrations.items():
        if col not in existing:
            conn.execute(sql)
            logger.info("DB migration: added column '%s'", col)
    conn.commit()


def init_db() -> None:
    """Create tables if they don't already exist."""
    with _get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id                   INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp            TEXT NOT NULL,
                symbol               TEXT NOT NULL,
                action               TEXT NOT NULL,
                quantity             INTEGER NOT NULL,
                entry_price          REAL,
                stop_loss            REAL,
                current_sl_price     REAL,
                target               REAL,
                trade_type           TEXT,
                reasoning            TEXT,
                confidence           REAL,
                self_correction_note TEXT,
                kite_order_id        TEXT,
                kite_sl_order_id     TEXT,
                outcome_pnl          REAL,
                exit_price           REAL,
                exit_timestamp       TEXT,
                status               TEXT DEFAULT 'open',
                partial_booked       INTEGER DEFAULT 0
            )
        """)
        _migrate_db(conn)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_trades_symbol
            ON trades (symbol)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_trades_status
            ON trades (status)
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS api_calls (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp     TEXT NOT NULL,
                model         TEXT NOT NULL,
                input_tokens  INTEGER DEFAULT 0,
                output_tokens INTEGER DEFAULT 0,
                cost_inr      REAL DEFAULT 0.0
            )
        """)
        conn.commit()
    logger.info("Journal DB initialised at %s", config.DB_FILE)


def log_trade(trade_data: dict[str, Any]) -> int:
    """Insert a new trade record; returns the new row id."""
    now_ist = datetime.now(IST).isoformat()

    # Initial risk in ₹ — capital lost if the original stop fires full-size.
    # This is the "R" denominator for expectancy; without it, P&L across
    # different position sizes can't be compared.
    initial_risk = None
    try:
        _entry = float(trade_data.get("price") or 0)
        _sl = float(trade_data.get("stop_loss") or 0)
        _qty = int(trade_data.get("quantity") or 0)
        if _entry > 0 and 0 < _sl < _entry and _qty > 0:
            initial_risk = round((_entry - _sl) * _qty, 2)
    except (TypeError, ValueError):
        pass

    with _get_conn() as conn:
        cur = conn.execute("""
            INSERT INTO trades (
                timestamp, symbol, action, quantity,
                entry_price, stop_loss, target, trade_type,
                reasoning, confidence, self_correction_note,
                kite_order_id, kite_sl_order_id, status,
                atr, strategy_type, initial_risk
            ) VALUES (
                :timestamp, :symbol, :action, :quantity,
                :entry_price, :stop_loss, :target, :trade_type,
                :reasoning, :confidence, :self_correction_note,
                :kite_order_id, :kite_sl_order_id, 'open',
                :atr, :strategy_type, :initial_risk
            )
        """, {
            "timestamp": trade_data.get("timestamp", now_ist),
            "symbol": trade_data.get("symbol", ""),
            "action": trade_data.get("action", ""),
            "quantity": trade_data.get("quantity", 0),
            "entry_price": trade_data.get("price"),
            "stop_loss": trade_data.get("stop_loss"),
            "target": trade_data.get("target"),
            "trade_type": trade_data.get("trade_type", "intraday"),
            "reasoning": trade_data.get("reasoning", ""),
            "confidence": trade_data.get("confidence"),
            "self_correction_note": trade_data.get("self_correction_note", ""),
            "kite_order_id": trade_data.get("kite_order_id", ""),
            "kite_sl_order_id": trade_data.get("kite_sl_order_id", ""),
            "atr": trade_data.get("atr"),
            "strategy_type": trade_data.get("strategy_type", "mr"),
            "initial_risk": initial_risk,
        })
        conn.commit()
        row_id = cur.lastrowid
    logger.info("Journal: logged trade id=%d symbol=%s action=%s",
                row_id, trade_data.get("symbol"), trade_data.get("action"))
    return row_id


def log_entry_signals(kite_order_id: str, signals: dict) -> None:
    """
    Persist scanner signal snapshot for bandit-weight learning.
    Call immediately after log_trade() so every BUY has its signals stored.
    """
    import json as _json
    try:
        payload = _json.dumps(signals)
        with _get_conn() as conn:
            conn.execute(
                "UPDATE trades SET entry_signals = :s WHERE kite_order_id = :oid",
                {"s": payload, "oid": kite_order_id},
            )
            conn.commit()
    except Exception as exc:
        logger.warning("log_entry_signals failed for %s: %s", kite_order_id, exc)


def get_all_closed_trades_with_signals() -> list[dict]:
    """
    Return all closed trades that have a stored entry_signals blob.
    Used by the bandit learning cycle to compute per-signal win rates.

    outcome_pnl here is the TOTAL trade P&L (outcome + partial booking) — a
    trade that banked +₹300 partial then scratched the runner is a WIN, not a
    loss. The bare outcome_pnl column was misclassifying those and skewing
    the signal weights.
    """
    import json as _json
    with _get_conn() as conn:
        rows = conn.execute("""
            SELECT kite_order_id,
                   COALESCE(outcome_pnl, 0) + COALESCE(partial_pnl, 0) AS outcome_pnl,
                   entry_signals
            FROM trades
            WHERE status = 'closed'
              AND outcome_pnl IS NOT NULL
              AND entry_signals IS NOT NULL
              AND entry_signals != ''
            ORDER BY id ASC
        """).fetchall()
    result = []
    for row in rows:
        try:
            result.append({
                "kite_order_id": row["kite_order_id"],
                "outcome_pnl":   row["outcome_pnl"],
                "signals":       _json.loads(row["entry_signals"]),
            })
        except Exception:
            pass
    return result


def update_outcome(kite_order_id: str, exit_price: float, pnl: float,
                   exit_reason: str = "") -> None:
    """Mark a trade as closed with its exit price, P&L, and WHY it exited.

    exit_reason vocabulary (keep stable — analysis groups by it):
      sl_hit | target_hit | time_stop | sector_collapse | eod_squareoff |
      loss_limit_squareoff | claude_halt | claude_sell | sl_or_external
    """
    now_ist = datetime.now(IST).isoformat()
    with _get_conn() as conn:
        conn.execute("""
            UPDATE trades
            SET outcome_pnl    = :pnl,
                exit_price     = :exit_price,
                exit_timestamp = :exit_ts,
                exit_reason    = :exit_reason,
                status         = 'closed'
            WHERE kite_order_id = :order_id
              AND status = 'open'
        """, {
            "pnl": pnl,
            "exit_price": exit_price,
            "exit_ts": now_ist,
            "exit_reason": exit_reason or "unknown",
            "order_id": kite_order_id,
        })
        conn.commit()
    logger.info("Journal: updated outcome order_id=%s pnl=%.2f reason=%s",
                kite_order_id, pnl, exit_reason or "unknown")


def update_excursions(ltp_by_symbol: dict[str, float]) -> None:
    """
    Update max-favorable / max-adverse excursion for every open trade.
    Called once per cycle with the LTP cache — 5-minute granularity is what we
    have, and it's enough to answer "did this trade ever reach +1R / -0.5R".
    """
    if not ltp_by_symbol:
        return
    with _get_conn() as conn:
        for symbol, ltp in ltp_by_symbol.items():
            if not ltp or ltp <= 0:
                continue
            conn.execute("""
                UPDATE trades
                SET mfe_price = MAX(COALESCE(mfe_price, entry_price), :ltp),
                    mae_price = MIN(COALESCE(mae_price, entry_price), :ltp)
                WHERE symbol = :symbol AND status = 'open'
            """, {"ltp": float(ltp), "symbol": symbol})
        conn.commit()


# ---------------------------------------------------------------------------
# Claude API cost tracking
# ---------------------------------------------------------------------------

def log_api_call(model: str, input_tokens: int, output_tokens: int) -> None:
    """Record one Claude API call's token usage and INR cost."""
    rates = config.CLAUDE_PRICING_USD_PER_MTOK.get(model, config.CLAUDE_PRICING_DEFAULT)
    cost_usd = (input_tokens * rates[0] + output_tokens * rates[1]) / 1_000_000
    cost_inr = round(cost_usd * config.USD_INR_RATE, 4)
    with _get_conn() as conn:
        conn.execute("""
            INSERT INTO api_calls (timestamp, model, input_tokens, output_tokens, cost_inr)
            VALUES (:ts, :model, :inp, :out, :cost)
        """, {
            "ts": datetime.now(IST).isoformat(),
            "model": model,
            "inp": int(input_tokens or 0),
            "out": int(output_tokens or 0),
            "cost": cost_inr,
        })
        conn.commit()


def get_api_cost(target_date: Optional[date] = None) -> dict:
    """Return {calls, cost_inr} for the given date (default today, IST).

    Timestamps carry a +05:30 offset which SQLite's date() normalizes to UTC,
    so shift back by 330 minutes to group by IST calendar day.
    """
    d = (target_date or datetime.now(IST).date()).isoformat()
    with _get_conn() as conn:
        row = conn.execute("""
            SELECT COUNT(*) AS calls, COALESCE(SUM(cost_inr), 0) AS cost_inr
            FROM api_calls WHERE date(timestamp, '+330 minutes') = :d
        """, {"d": d}).fetchone()
    return {"calls": row["calls"], "cost_inr": round(row["cost_inr"], 2)}


# ---------------------------------------------------------------------------
# Expectancy / kill-criteria analytics
# ---------------------------------------------------------------------------

def get_expectancy_stats(since_date: str) -> dict:
    """
    Expectancy in R over closed trades since `since_date` (inclusive) that have
    a valid initial_risk. R per trade = (outcome_pnl + partial_pnl) / initial_risk.
    Returns {n, wins, expectancy_r, total_r}.
    """
    with _get_conn() as conn:
        rows = conn.execute("""
            SELECT COALESCE(outcome_pnl, 0) + COALESCE(partial_pnl, 0) AS pnl,
                   initial_risk
            FROM trades
            WHERE status = 'closed'
              AND date(timestamp) >= :since
              AND initial_risk IS NOT NULL AND initial_risk > 0
        """, {"since": since_date}).fetchall()
    if not rows:
        return {"n": 0, "wins": 0, "expectancy_r": 0.0, "total_r": 0.0}
    r_values = [r["pnl"] / r["initial_risk"] for r in rows]
    wins = sum(1 for r in r_values if r > 0)
    total_r = sum(r_values)
    return {
        "n": len(r_values),
        "wins": wins,
        "expectancy_r": round(total_r / len(r_values), 3),
        "total_r": round(total_r, 2),
    }


def get_exit_reason_breakdown(target_date: Optional[date] = None) -> list[dict]:
    """Per-exit-reason trade count and net P&L for the given date (default today)."""
    d = (target_date or datetime.now(IST).date()).isoformat()
    with _get_conn() as conn:
        rows = conn.execute("""
            SELECT COALESCE(exit_reason, 'unknown') AS reason,
                   COUNT(*) AS n,
                   ROUND(SUM(COALESCE(outcome_pnl, 0) + COALESCE(partial_pnl, 0)), 2) AS net_pnl
            FROM trades
            WHERE status = 'closed' AND date(exit_timestamp, '+330 minutes') = :d
            GROUP BY reason ORDER BY net_pnl
        """, {"d": d}).fetchall()
    return [dict(r) for r in rows]


def update_trailing_sl(kite_order_id: str, new_sl_price: float, new_sl_order_id: str) -> None:
    """Update the live trailing SL price and replace the SL order ID."""
    with _get_conn() as conn:
        conn.execute("""
            UPDATE trades
            SET current_sl_price = :sl_price,
                kite_sl_order_id  = :sl_order_id
            WHERE kite_order_id = :order_id AND status = 'open'
        """, {"sl_price": new_sl_price, "sl_order_id": new_sl_order_id, "order_id": kite_order_id})
        conn.commit()
    logger.info("Journal: trailing SL updated order_id=%s new_sl=%.2f", kite_order_id, new_sl_price)


def mark_partial_booked(kite_order_id: str, remaining_qty: int, partial_pnl: float = 0.0) -> None:
    """Record that 50% has been exited; store partial P&L and update remaining quantity."""
    with _get_conn() as conn:
        conn.execute("""
            UPDATE trades
            SET partial_booked = 1,
                quantity       = :qty,
                partial_pnl    = COALESCE(partial_pnl, 0) + :pnl
            WHERE kite_order_id = :order_id AND status = 'open'
        """, {"qty": remaining_qty, "pnl": partial_pnl, "order_id": kite_order_id})
        conn.commit()
    logger.info("Journal: partial booking recorded order_id=%s remaining=%d partial_pnl=%.2f",
                kite_order_id, remaining_qty, partial_pnl)


def update_sl_order_id(kite_order_id: str, kite_sl_order_id: str) -> None:
    """Attach the SL order ID to an existing trade record."""
    with _get_conn() as conn:
        conn.execute("""
            UPDATE trades
            SET kite_sl_order_id = :sl_id
            WHERE kite_order_id = :order_id
        """, {"sl_id": kite_sl_order_id, "order_id": kite_order_id})
        conn.commit()


def get_recent_trades(n: int = 5) -> list[dict]:
    """Return the n most recent trades (any status) for Claude context."""
    with _get_conn() as conn:
        rows = conn.execute("""
            SELECT * FROM trades
            ORDER BY id DESC
            LIMIT :n
        """, {"n": n}).fetchall()
    return [dict(r) for r in rows]


def get_open_trades() -> list[dict]:
    """Return all currently open trades."""
    with _get_conn() as conn:
        rows = conn.execute("""
            SELECT * FROM trades WHERE status = 'open'
            ORDER BY id DESC
        """).fetchall()
    return [dict(r) for r in rows]


def get_trades_by_date(target_date: Optional[date] = None) -> list[dict]:
    """Return all closed trades for target_date (defaults to today IST). No row limit."""
    if target_date is None:
        target_date = datetime.now(IST).date()
    date_str = target_date.isoformat()
    with _get_conn() as conn:
        rows = conn.execute("""
            SELECT * FROM trades
            WHERE date(timestamp) = :date AND status = 'closed'
            ORDER BY id ASC
        """, {"date": date_str}).fetchall()
    return [dict(r) for r in rows]


def get_today_exits() -> list[dict]:
    """
    Return today's closed trades with exit info, ordered by exit time.
    Used by market_data to enforce per-symbol cooldown and price-gate re-entry rules.
    """
    today = datetime.now(IST).date().isoformat()
    with _get_conn() as conn:
        rows = conn.execute("""
            SELECT symbol, exit_timestamp, exit_price, outcome_pnl, quantity
            FROM trades
            WHERE date(timestamp) = :date
              AND status = 'closed'
              AND exit_timestamp IS NOT NULL
            ORDER BY exit_timestamp ASC
        """, {"date": today}).fetchall()
    return [dict(r) for r in rows]


def get_daily_summary(target_date: Optional[date] = None) -> dict:
    """Return aggregated stats for target_date (defaults to today IST)."""
    if target_date is None:
        target_date = datetime.now(IST).date()
    date_str = target_date.isoformat()  # e.g. "2025-05-27"

    with _get_conn() as conn:
        row = conn.execute("""
            SELECT
                COUNT(*)  AS total,
                SUM(CASE WHEN outcome_pnl + COALESCE(partial_pnl, 0) > 0 THEN 1 ELSE 0 END) AS wins,
                SUM(CASE WHEN outcome_pnl + COALESCE(partial_pnl, 0) < 0 THEN 1 ELSE 0 END) AS losses,
                COALESCE(SUM(outcome_pnl + COALESCE(partial_pnl, 0)), 0) AS realized_pnl,
                MAX(outcome_pnl + COALESCE(partial_pnl, 0)) AS best_pnl,
                MIN(outcome_pnl + COALESCE(partial_pnl, 0)) AS worst_pnl
            FROM trades
            WHERE date(timestamp) = :date AND status = 'closed'
        """, {"date": date_str}).fetchone()

        # best / worst symbols (use total P&L including partial bookings)
        best_row = conn.execute("""
            SELECT symbol, outcome_pnl + COALESCE(partial_pnl, 0) AS total_pnl FROM trades
            WHERE date(timestamp) = :date AND status = 'closed'
            ORDER BY total_pnl DESC LIMIT 1
        """, {"date": date_str}).fetchone()

        worst_row = conn.execute("""
            SELECT symbol, outcome_pnl + COALESCE(partial_pnl, 0) AS total_pnl FROM trades
            WHERE date(timestamp) = :date AND status = 'closed'
            ORDER BY total_pnl ASC LIMIT 1
        """, {"date": date_str}).fetchone()

        notes_rows = conn.execute("""
            SELECT self_correction_note FROM trades
            WHERE date(timestamp) = :date
              AND self_correction_note IS NOT NULL
              AND self_correction_note != ''
        """, {"date": date_str}).fetchall()

    notes = list(dict.fromkeys(r["self_correction_note"] for r in notes_rows))

    return {
        "date": date_str,
        "total": row["total"] or 0,
        "wins": row["wins"] or 0,
        "losses": row["losses"] or 0,
        "realized_pnl": row["realized_pnl"] or 0.0,
        "best_trade": {"symbol": best_row["symbol"], "pnl": best_row["total_pnl"]} if best_row else None,
        "worst_trade": {"symbol": worst_row["symbol"], "pnl": worst_row["total_pnl"]} if worst_row else None,
        "self_correction_notes": notes,
    }
