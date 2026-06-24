"""
market_scanner.py — End-of-day NSE market activity tracker.

Fetches today's top gainers and most-active-by-volume stocks from NSE after
market close, stores them in the watchlist_candidates DB table, and surfaces
stocks that keep appearing repeatedly as potential universe additions.

Data sources (in priority order):
  1. NSE public API  — official intraday data, requires cookie session
  2. yfinance        — fallback, slightly delayed but reliable

Schedule: runs at 3:35pm IST via _job_market_scan in main.py.
"""

import logging
import sqlite3
import time
from datetime import datetime, date, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

import requests

import config

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")

# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

_DB_FILE = config.DB_FILE
_conn: Optional[sqlite3.Connection] = None


def _get_conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = sqlite3.connect(_DB_FILE, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL")
    return _conn


def init_scanner_db() -> None:
    """Create watchlist + dynamic universe tables if they don't exist."""
    with _get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS watchlist_candidates (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                date        TEXT NOT NULL,
                symbol      TEXT NOT NULL,
                reason      TEXT NOT NULL,
                pct_change  REAL,
                volume_cr   REAL,
                close_price REAL,
                rank        INTEGER,
                UNIQUE(date, symbol, reason)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_wl_symbol ON watchlist_candidates(symbol)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_wl_date   ON watchlist_candidates(date)
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS dynamic_universe (
                symbol            TEXT PRIMARY KEY,
                added_date        TEXT NOT NULL,
                source            TEXT NOT NULL,
                appearances       INTEGER DEFAULT 0,
                trades_count      INTEGER DEFAULT 0,
                wins              INTEGER DEFAULT 0,
                losses            INTEGER DEFAULT 0,
                net_pnl           REAL DEFAULT 0.0,
                last_traded_date  TEXT,
                status            TEXT DEFAULT 'active',
                probation_date    TEXT,
                removed_date      TEXT,
                removed_reason    TEXT
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_du_status ON dynamic_universe(status)
        """)
        conn.commit()
    logger.info("Scanner DB initialised (watchlist + dynamic_universe)")


# ---------------------------------------------------------------------------
# NSE API fetch
# ---------------------------------------------------------------------------

_NSE_BASE = "https://www.nseindia.com"
_NSE_GAINERS    = f"{_NSE_BASE}/api/live-analysis-variations?index=gainers"
_NSE_ACTIVE_VOL = f"{_NSE_BASE}/api/live-analysis-most-active-securities?index=volume&limit=25"
_NSE_ACTIVE_VAL = f"{_NSE_BASE}/api/live-analysis-most-active-securities?index=value&limit=25"

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept":          "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer":         "https://www.nseindia.com/market-data/top-gainers-losers",
}

_nse_session: Optional[requests.Session] = None


def _get_nse_session() -> requests.Session:
    global _nse_session
    if _nse_session is None:
        s = requests.Session()
        s.headers.update(_HEADERS)
        try:
            s.get(_NSE_BASE, timeout=10)
            time.sleep(1)
        except Exception as exc:
            logger.warning("NSE session init: %s", exc)
        _nse_session = s
    return _nse_session


def _nse_get(url: str) -> Optional[list]:
    """Call one NSE API endpoint, return list of dicts or None."""
    try:
        s = _get_nse_session()
        r = s.get(url, timeout=15)
        r.raise_for_status()
        data = r.json()
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            # Most-active endpoints: {"data": [...]}
            if "data" in data and isinstance(data["data"], list):
                return data["data"]
            # Gainers/losers endpoint: {"allSec": {"data": [...]}, "NIFTY": {...}, ...}
            # Use allSec which covers all NSE equities
            all_sec = data.get("allSec", {})
            if isinstance(all_sec, dict) and "data" in all_sec:
                return all_sec["data"]
            return data.get("SECURITIES") or []
    except Exception as exc:
        logger.warning("NSE API failed (%s): %s", url.split("?")[0].split("/")[-1], exc)
    return None


def _parse_nse_movers(raw: list, reason: str) -> list[dict]:
    """Normalise NSE API rows into a common dict format."""
    out = []
    for i, item in enumerate(raw[:25], start=1):
        try:
            sym = (
                item.get("symbol") or item.get("Symbol") or ""
            ).strip().upper()
            if not sym or "-" in sym:          # skip F&O symbols like NIFTY-I
                continue
            # % change — gainers use "perChange", most-active use "pChange"
            pct = float(
                item.get("perChange") or item.get("pChange") or
                item.get("netPrice") or item.get("percentChange") or 0
            )
            # Volume in crores:
            #   most-active: totalTradedValue in rupees → /1e7
            #   gainers:     turnover in lakhs → /100
            traded_val = float(item.get("totalTradedValue") or 0)
            turnover_lakh = float(item.get("turnover") or 0)
            vol_cr = float(
                item.get("turnoverInCrores") or
                (turnover_lakh / 100 if turnover_lakh else 0) or
                (traded_val / 1e7)
            )
            close = float(
                item.get("ltp") or item.get("lastPrice") or item.get("closePrice") or 0
            )
            out.append({
                "symbol":    sym,
                "reason":    reason,
                "pct_change": round(pct, 2),
                "volume_cr": round(vol_cr, 2),
                "close_price": round(close, 2),
                "rank":      i,
            })
        except Exception:
            continue
    return out


# ---------------------------------------------------------------------------
# yfinance fallback
# ---------------------------------------------------------------------------

def _fetch_via_yfinance() -> list[dict]:
    """
    Compute today's top movers from yfinance daily candles on the stock universe.
    Slower but always available. Returns same format as _parse_nse_movers().
    """
    import yfinance as yf
    import pandas as pd

    logger.info("Market scanner: using yfinance fallback")
    movers = []
    universe = config.STOCK_UNIVERSE

    try:
        tickers_str = " ".join(f"{s}.NS" for s in universe)
        df = yf.download(
            tickers_str, period="2d", interval="1d",
            progress=False, auto_adjust=True, group_by="ticker",
        )
        if df.empty:
            return []

        for sym in universe:
            ticker = f"{sym}.NS"
            try:
                if isinstance(df.columns, pd.MultiIndex):
                    o = float(df[ticker]["Open"].iloc[-1])
                    c = float(df[ticker]["Close"].iloc[-1])
                    v = float(df[ticker]["Volume"].iloc[-1])
                else:
                    if len(universe) == 1:
                        o = float(df["Open"].iloc[-1])
                        c = float(df["Close"].iloc[-1])
                        v = float(df["Volume"].iloc[-1])
                    else:
                        continue

                if o <= 0:
                    continue
                pct      = round((c - o) / o * 100, 2)
                vol_cr   = round(c * v / 1e7, 2)
                movers.append({"symbol": sym, "pct": pct, "vol_cr": vol_cr, "close": round(c, 2)})
            except Exception:
                continue
    except Exception as exc:
        logger.warning("yfinance bulk fetch failed: %s", exc)
        return []

    movers.sort(key=lambda x: x["pct"], reverse=True)

    result = []
    for i, m in enumerate(movers[:15], 1):
        result.append({"symbol": m["symbol"], "reason": "top_gainer_yf",
                        "pct_change": m["pct"], "volume_cr": m["vol_cr"],
                        "close_price": m["close"], "rank": i})

    vol_sorted = sorted(movers, key=lambda x: -x["vol_cr"])
    for i, m in enumerate(vol_sorted[:15], 1):
        result.append({"symbol": m["symbol"], "reason": "most_active_vol_yf",
                        "pct_change": m["pct"], "volume_cr": m["vol_cr"],
                        "close_price": m["close"], "rank": i})

    return result


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def fetch_daily_movers(today: Optional[str] = None) -> list[dict]:
    """
    Fetch today's market movers from NSE (gainers + most-active-by-volume).
    Falls back to yfinance if NSE is unreachable.
    Returns a list of normalised dicts ready for DB insertion.
    """
    if today is None:
        today = datetime.now(IST).date().isoformat()

    all_entries: list[dict] = []
    nse_ok = False

    # --- NSE gainers ---
    raw_gainers = _nse_get(_NSE_GAINERS)
    if raw_gainers:
        all_entries.extend(_parse_nse_movers(raw_gainers, "top_gainer"))
        nse_ok = True

    # --- NSE most active by volume ---
    raw_vol = _nse_get(_NSE_ACTIVE_VOL)
    if raw_vol:
        all_entries.extend(_parse_nse_movers(raw_vol, "most_active_vol"))
        nse_ok = True

    # --- NSE most active by value ---
    raw_val = _nse_get(_NSE_ACTIVE_VAL)
    if raw_val:
        all_entries.extend(_parse_nse_movers(raw_val, "most_active_val"))

    if not nse_ok:
        logger.warning("NSE API unavailable — falling back to yfinance for market scan")
        all_entries = _fetch_via_yfinance()

    logger.info(
        "Market scan complete: %d entries (%s)",
        len(all_entries),
        "NSE" if nse_ok else "yfinance fallback",
    )
    return all_entries


def save_daily_movers(entries: list[dict], today: Optional[str] = None) -> int:
    """
    Persist today's market mover entries to the DB.
    Returns the number of new rows inserted.
    """
    if not entries:
        return 0
    if today is None:
        today = datetime.now(IST).date().isoformat()

    inserted = 0
    with _get_conn() as conn:
        for e in entries:
            try:
                conn.execute("""
                    INSERT OR REPLACE INTO watchlist_candidates
                        (date, symbol, reason, pct_change, volume_cr, close_price, rank)
                    VALUES (:date, :symbol, :reason, :pct_change, :volume_cr, :close_price, :rank)
                """, {
                    "date":        today,
                    "symbol":      e["symbol"],
                    "reason":      e["reason"],
                    "pct_change":  e.get("pct_change"),
                    "volume_cr":   e.get("volume_cr"),
                    "close_price": e.get("close_price"),
                    "rank":        e.get("rank"),
                })
                inserted += conn.execute("SELECT changes()").fetchone()[0]
            except Exception as exc:
                logger.warning("Watchlist insert failed for %s: %s", e.get("symbol"), exc)
        conn.commit()

    logger.info("Watchlist: %d new entries saved for %s", inserted, today)
    return inserted


def get_emerging_candidates(
    lookback_days: int = 30,
    min_appearances: int = 3,
) -> list[dict]:
    """
    Return stocks that appeared in top movers/gainers on multiple recent days.
    These are candidates for adding to the trading universe.

    Returns list of dicts: {symbol, appearances, avg_pct, max_pct, last_seen, in_universe}
    Sorted by appearances descending.
    """
    cutoff = (datetime.now(IST).date() - timedelta(days=lookback_days)).isoformat()
    universe_set = set(config.STOCK_UNIVERSE)

    with _get_conn() as conn:
        rows = conn.execute("""
            SELECT
                symbol,
                COUNT(DISTINCT date)       AS appearances,
                ROUND(AVG(pct_change), 2)  AS avg_pct,
                ROUND(MAX(pct_change), 2)  AS max_pct,
                MAX(date)                  AS last_seen,
                COUNT(DISTINCT reason)     AS reason_diversity
            FROM watchlist_candidates
            WHERE date >= :cutoff
            GROUP BY symbol
            HAVING appearances >= :min_apps
            ORDER BY appearances DESC, avg_pct DESC
            LIMIT 30
        """, {"cutoff": cutoff, "min_apps": min_appearances}).fetchall()

    return [
        {
            "symbol":          r["symbol"],
            "appearances":     r["appearances"],
            "avg_pct":         r["avg_pct"],
            "max_pct":         r["max_pct"],
            "last_seen":       r["last_seen"],
            "reason_diversity": r["reason_diversity"],
            "in_universe":     r["symbol"] in universe_set,
        }
        for r in rows
    ]


def get_todays_summary(today: Optional[str] = None) -> dict:
    """
    Return today's top movers grouped by reason, for the daily Telegram summary.
    """
    if today is None:
        today = datetime.now(IST).date().isoformat()

    universe_set = set(config.STOCK_UNIVERSE)
    result: dict[str, list] = {}

    with _get_conn() as conn:
        rows = conn.execute("""
            SELECT symbol, reason, pct_change, volume_cr, rank
            FROM watchlist_candidates
            WHERE date = :today
            ORDER BY reason, rank
        """, {"today": today}).fetchall()

    for r in rows:
        cat = r["reason"]
        if cat not in result:
            result[cat] = []
        result[cat].append({
            "symbol":     r["symbol"],
            "pct_change": r["pct_change"],
            "volume_cr":  r["volume_cr"],
            "rank":       r["rank"],
            "new":        r["symbol"] not in universe_set,
        })

    return result


def run_daily_scan() -> str:
    """
    Full end-of-day scan pipeline. Fetch → save → return formatted Telegram message.
    Called from main.py at 3:35pm IST.
    """
    init_scanner_db()
    today = datetime.now(IST).date().isoformat()

    entries = fetch_daily_movers(today)
    if not entries:
        logger.warning("Market scan returned no data")
        return ""

    save_daily_movers(entries, today)

    summary  = get_todays_summary(today)
    emerging = get_emerging_candidates(lookback_days=30, min_appearances=3)

    # --- Format Telegram message ---
    lines = ["📊 <b>Market Scan — End of Day</b>"]
    div   = "─" * 28

    # Top gainers (show top 5, highlight stocks not in our universe)
    gainers = summary.get("top_gainer") or summary.get("top_gainer_yf") or []
    if gainers:
        lines.append(f"<code>{div}</code>")
        lines.append("🚀 <b>Top Gainers:</b>")
        for g in gainers[:8]:
            tag = " ⭐ NEW" if g["new"] else ""
            lines.append(f"  {g['rank']:>2}. <b>{g['symbol']}</b> {g['pct_change']:+.1f}%{tag}")

    # Most active by volume (top 8, flag new ones)
    active = summary.get("most_active_vol") or summary.get("most_active_vol_yf") or []
    new_active = [a for a in active if a["new"]]
    if new_active:
        lines.append(f"<code>{div}</code>")
        lines.append("⚡ <b>High-Volume (not in universe):</b>")
        for a in new_active[:5]:
            lines.append(
                f"  {a['rank']:>2}. <b>{a['symbol']}</b> "
                f"₹{a['volume_cr']:.0f}Cr  {a['pct_change']:+.1f}%"
            )

    # Emerging candidates (seen 3+ times in last 30 days but not in universe)
    new_emerging = [e for e in emerging if not e["in_universe"]]
    if new_emerging:
        lines.append(f"<code>{div}</code>")
        lines.append("🔍 <b>Emerging candidates (3+ appearances, 30 days):</b>")
        for e in new_emerging[:8]:
            lines.append(
                f"  <b>{e['symbol']}</b> — {e['appearances']}× seen  "
                f"avg {e['avg_pct']:+.1f}%  last {e['last_seen']}"
            )
        lines.append("  → Consider adding these to STOCK_UNIVERSE")

    already_in = [e for e in emerging if e["in_universe"]]
    if already_in:
        lines.append(f"<code>{div}</code>")
        lines.append("✅ <b>Universe stocks in top movers (3+ days):</b>")
        for e in already_in[:6]:
            lines.append(f"  <b>{e['symbol']}</b> {e['appearances']}× | avg {e['avg_pct']:+.1f}%")

    msg = "\n".join(lines)
    logger.info("Market scan summary built — %d entries, %d emerging", len(entries), len(new_emerging))
    return msg


# ---------------------------------------------------------------------------
# Dynamic universe management
# ---------------------------------------------------------------------------
#
# The trading universe is the union of:
#   - SEED stocks (config.STOCK_UNIVERSE) — never auto-removed, baseline floor
#   - DYNAMIC stocks promoted from watchlist_candidates by promote_emerging_stocks()
#
# Stocks earn their way in by repeatedly appearing in NSE top-mover scans, and
# lose their seat after a quantifiable losing streak (probation → removed).

# Promotion thresholds
_PROMO_LOOKBACK_DAYS    = 10
_PROMO_MIN_APPEARANCES  = 3
_PROMO_MIN_AVG_VOL_CR   = 100.0    # ₹100 Cr/day average traded value
_PROMO_MIN_PRICE        = 50.0
_PROMO_MAX_PRICE        = 10000.0
_PROMO_DAILY_CAP        = 5         # max new additions per day

# Demotion thresholds — applied only to status='active' dynamic adds
_DEMOTE_MIN_TRADES_WR    = 10       # need ≥10 trades to judge win rate
_DEMOTE_MAX_WIN_RATE     = 0.25
_DEMOTE_MIN_TRADES_PNL   = 5
_DEMOTE_MAX_NET_PNL      = -2000.0
_DEMOTE_STALE_DAYS       = 60       # no appearances + no trades

# Probation grace period — once flagged, get N more days to recover
_PROBATION_DAYS          = 7


def bootstrap_universe_seed() -> int:
    """
    One-time: seed dynamic_universe with every symbol from config.STOCK_UNIVERSE.
    Idempotent — re-running adds only new seed symbols. Returns count inserted.
    """
    today = datetime.now(IST).date().isoformat()
    inserted = 0
    with _get_conn() as conn:
        for sym in config.STOCK_UNIVERSE:
            cur = conn.execute("""
                INSERT OR IGNORE INTO dynamic_universe
                    (symbol, added_date, source, status)
                VALUES (?, ?, 'seed', 'active')
            """, (sym, today))
            inserted += cur.rowcount
        conn.commit()
    if inserted:
        logger.info("Universe seeded: %d new seed symbols", inserted)
    return inserted


def get_active_universe() -> list[str]:
    """
    Return the live trading universe — seed stocks + active dynamic adds.
    Falls back to config.STOCK_UNIVERSE if the DB is missing or empty.
    Always callable; safe at module import time.
    """
    seed = list(config.STOCK_UNIVERSE)
    try:
        with _get_conn() as conn:
            rows = conn.execute("""
                SELECT symbol FROM dynamic_universe WHERE status = 'active'
            """).fetchall()
        dynamic_syms = [r["symbol"] for r in rows]
    except Exception as exc:
        logger.warning("get_active_universe: DB unavailable (%s) — using seed only", exc)
        return seed

    # Union, preserving seed order then appending new dynamic adds
    seen = set(seed)
    merged = list(seed)
    for s in dynamic_syms:
        if s not in seen:
            seen.add(s)
            merged.append(s)
    return merged


def _compute_symbol_stats(symbol: str) -> dict:
    """Pull trade stats for one symbol from the trades table."""
    with _get_conn() as conn:
        row = conn.execute("""
            SELECT
                COUNT(*)                                        AS trades_count,
                SUM(CASE WHEN outcome_pnl > 0 THEN 1 ELSE 0 END) AS wins,
                SUM(CASE WHEN outcome_pnl <= 0 THEN 1 ELSE 0 END) AS losses,
                COALESCE(SUM(outcome_pnl), 0.0)                  AS net_pnl,
                MAX(date(timestamp))                            AS last_traded_date
            FROM trades
            WHERE symbol = ? AND status = 'closed'
        """, (symbol,)).fetchone()
    return {
        "trades_count":      row["trades_count"] or 0,
        "wins":              row["wins"] or 0,
        "losses":            row["losses"] or 0,
        "net_pnl":           round(row["net_pnl"] or 0.0, 2),
        "last_traded_date":  row["last_traded_date"],
    }


def _refresh_universe_stats() -> None:
    """Sync trades_count/wins/losses/net_pnl/last_traded_date for every entry."""
    with _get_conn() as conn:
        symbols = [r["symbol"] for r in conn.execute(
            "SELECT symbol FROM dynamic_universe"
        ).fetchall()]

        for sym in symbols:
            stats = _compute_symbol_stats(sym)
            conn.execute("""
                UPDATE dynamic_universe
                SET trades_count = :trades_count,
                    wins         = :wins,
                    losses       = :losses,
                    net_pnl      = :net_pnl,
                    last_traded_date = :last_traded_date
                WHERE symbol = :symbol
            """, {**stats, "symbol": sym})
        conn.commit()


def promote_emerging_stocks() -> list[dict]:
    """
    Daily ADD job — promote up to _PROMO_DAILY_CAP stocks from watchlist_candidates
    that meet the appearance/liquidity/price thresholds and are not yet tracked.

    Returns list of {symbol, appearances, avg_vol_cr, avg_pct, close_price}
    for each newly added entry.
    """
    today_str = datetime.now(IST).date().isoformat()
    cutoff = (
        datetime.now(IST).date() - timedelta(days=_PROMO_LOOKBACK_DAYS)
    ).isoformat()

    with _get_conn() as conn:
        # Aggregate watchlist appearances over lookback window
        rows = conn.execute("""
            SELECT
                w.symbol,
                COUNT(DISTINCT w.date)         AS appearances,
                ROUND(AVG(w.pct_change), 2)    AS avg_pct,
                ROUND(AVG(w.volume_cr), 2)     AS avg_vol_cr,
                ROUND(AVG(w.close_price), 2)   AS close_price
            FROM watchlist_candidates w
            LEFT JOIN dynamic_universe d ON d.symbol = w.symbol
            WHERE w.date >= :cutoff
              AND d.symbol IS NULL
            GROUP BY w.symbol
            -- HAVING must use explicit aggregates: the bare alias `appearances`
            -- resolves to dynamic_universe.appearances (NULL on every LEFT JOIN
            -- miss), which silently filtered out ALL candidates — the promotion
            -- job reported "+0 promotions" forever. Found 2026-06-12.
            HAVING COUNT(DISTINCT w.date) >= :min_apps
               AND AVG(w.volume_cr)       >= :min_vol
               AND AVG(w.close_price) BETWEEN :min_price AND :max_price
            ORDER BY COUNT(DISTINCT w.date) DESC, AVG(w.volume_cr) DESC
            LIMIT :cap
        """, {
            "cutoff":    cutoff,
            "min_apps":  _PROMO_MIN_APPEARANCES,
            "min_vol":   _PROMO_MIN_AVG_VOL_CR,
            "min_price": _PROMO_MIN_PRICE,
            "max_price": _PROMO_MAX_PRICE,
            "cap":       _PROMO_DAILY_CAP,
        }).fetchall()

        promoted = []
        for r in rows:
            conn.execute("""
                INSERT INTO dynamic_universe
                    (symbol, added_date, source, appearances, status)
                VALUES (?, ?, 'emerging', ?, 'active')
            """, (r["symbol"], today_str, r["appearances"]))
            promoted.append({
                "symbol":       r["symbol"],
                "appearances":  r["appearances"],
                "avg_pct":      r["avg_pct"],
                "avg_vol_cr":   r["avg_vol_cr"],
                "close_price":  r["close_price"],
            })
        conn.commit()

    if promoted:
        logger.info(
            "Universe promoted: %d new emerging stocks — %s",
            len(promoted), ", ".join(p["symbol"] for p in promoted),
        )
    return promoted


def evaluate_universe_removals() -> dict:
    """
    Weekly REMOVE job — flag underperforming dynamic adds and graduate
    previously-flagged ones from 'probation' to 'removed' if they didn't recover.

    Seed stocks (source='seed') are never removed. Two-stage:
      stage 1: active → probation (loser/money-loser/stale criteria)
      stage 2: probation → removed (if still failing after _PROBATION_DAYS)

    Returns {"to_probation": [...], "removed": [...], "rehabilitated": [...]}.
    """
    today = datetime.now(IST).date()
    today_str = today.isoformat()
    probation_cutoff = (today - timedelta(days=_PROBATION_DAYS)).isoformat()
    stale_cutoff     = (today - timedelta(days=_DEMOTE_STALE_DAYS)).isoformat()

    _refresh_universe_stats()

    to_probation: list[dict] = []
    removed:      list[dict] = []
    rehabilitated: list[dict] = []

    with _get_conn() as conn:
        # --- Stage 2: probation → removed (or rehabilitated) ---
        prob_rows = conn.execute("""
            SELECT * FROM dynamic_universe
            WHERE status = 'probation'
              AND source != 'seed'
              AND probation_date <= ?
        """, (probation_cutoff,)).fetchall()

        for r in prob_rows:
            reason = _check_demotion_reason(dict(r), stale_cutoff)
            if reason:
                conn.execute("""
                    UPDATE dynamic_universe
                    SET status = 'removed',
                        removed_date = ?,
                        removed_reason = ?
                    WHERE symbol = ?
                """, (today_str, reason, r["symbol"]))
                removed.append({"symbol": r["symbol"], "reason": reason,
                                "net_pnl": r["net_pnl"], "trades": r["trades_count"]})
            else:
                conn.execute("""
                    UPDATE dynamic_universe
                    SET status = 'active', probation_date = NULL
                    WHERE symbol = ?
                """, (r["symbol"],))
                rehabilitated.append({"symbol": r["symbol"],
                                      "net_pnl": r["net_pnl"], "trades": r["trades_count"]})

        # --- Stage 1: active → probation ---
        active_rows = conn.execute("""
            SELECT * FROM dynamic_universe
            WHERE status = 'active' AND source != 'seed'
        """).fetchall()

        for r in active_rows:
            reason = _check_demotion_reason(dict(r), stale_cutoff)
            if reason:
                conn.execute("""
                    UPDATE dynamic_universe
                    SET status = 'probation', probation_date = ?
                    WHERE symbol = ?
                """, (today_str, r["symbol"]))
                to_probation.append({"symbol": r["symbol"], "reason": reason,
                                     "net_pnl": r["net_pnl"], "trades": r["trades_count"]})

        conn.commit()

    if to_probation or removed or rehabilitated:
        logger.info(
            "Universe cleanup: %d → probation, %d removed, %d rehabilitated",
            len(to_probation), len(removed), len(rehabilitated),
        )
    return {"to_probation": to_probation, "removed": removed,
            "rehabilitated": rehabilitated}


def _check_demotion_reason(row: dict, stale_cutoff: str) -> Optional[str]:
    """Return demotion reason string if symbol fails any criterion, else None."""
    trades = row.get("trades_count", 0) or 0
    wins   = row.get("wins", 0) or 0
    pnl    = row.get("net_pnl", 0.0) or 0.0
    last_traded  = row.get("last_traded_date")
    added_date   = row.get("added_date")

    if trades >= _DEMOTE_MIN_TRADES_WR:
        wr = wins / trades
        if wr < _DEMOTE_MAX_WIN_RATE:
            return f"low win rate ({wr:.0%} on {trades} trades)"

    if trades >= _DEMOTE_MIN_TRADES_PNL and pnl < _DEMOTE_MAX_NET_PNL:
        return f"net loss ₹{pnl:.0f} over {trades} trades"

    # Stale: present for ≥stale_days AND no recent activity (no trade + no scan hit)
    if added_date and added_date <= stale_cutoff:
        last_seen = last_traded or "0000-00-00"
        if last_seen < stale_cutoff:
            # Also confirm no recent watchlist appearance
            with _get_conn() as conn:
                hit = conn.execute("""
                    SELECT 1 FROM watchlist_candidates
                    WHERE symbol = ? AND date >= ?
                    LIMIT 1
                """, (row["symbol"], stale_cutoff)).fetchone()
            if not hit:
                return f"stale (no trade or scan hit in {_DEMOTE_STALE_DAYS}d)"

    return None


def get_universe_snapshot() -> dict:
    """Return current universe composition for Telegram digests / debugging."""
    with _get_conn() as conn:
        rows = conn.execute("""
            SELECT status, source, COUNT(*) AS n
            FROM dynamic_universe
            GROUP BY status, source
        """).fetchall()
    counts: dict[str, int] = {}
    for r in rows:
        counts[f"{r['status']}_{r['source']}"] = r["n"]
    counts["active_total"] = sum(n for k, n in counts.items() if k.startswith("active_"))
    return counts


# ---------------------------------------------------------------------------
# Swing universe (2026-06-18) — broad liquid set (NSE Nifty 500), replacing the
# intraday-curated dynamic_universe for swing scanning. Far wider net (500 vs
# ~130) while still excluding illiquid penny stocks that don't mean-revert.
# ---------------------------------------------------------------------------

_SWING_UNIVERSE_FILE = "swing_universe.json"
_NSE_NIFTY500 = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"


def refresh_swing_universe() -> int:
    """Fetch the current Nifty 500 constituents from NSE and persist them.
    Returns the count saved, or 0 on failure (existing file is kept)."""
    import csv as _csv, io as _io, json as _json, datetime as _dt
    try:
        r = requests.get(_NSE_NIFTY500, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        r.raise_for_status()
        syms = sorted({
            row["Symbol"].strip()
            for row in _csv.DictReader(_io.StringIO(r.text))
            if row.get("Series", "").strip() == "EQ" and row.get("Symbol", "").strip()
        })
        if len(syms) < 100:
            logger.warning("Swing universe refresh: only %d symbols — keeping existing", len(syms))
            return 0
        with open(_SWING_UNIVERSE_FILE, "w") as f:
            _json.dump({"updated": _dt.date.today().isoformat(),
                        "source": "NSE Nifty 500", "symbols": syms}, f, indent=0)
        logger.info("Swing universe refreshed: %d Nifty 500 stocks", len(syms))
        return len(syms)
    except Exception as exc:
        logger.warning("Swing universe refresh failed (%s) — keeping existing file", exc)
        return 0


def get_swing_universe() -> list[str]:
    """Return the broad liquid swing universe (Nifty 500). Refreshes if the
    cached file is missing or older than 7 days. Falls back to STOCK_UNIVERSE."""
    import json as _json, datetime as _dt, os as _os
    path = _SWING_UNIVERSE_FILE
    stale = True
    try:
        if _os.path.exists(path):
            data = _json.load(open(path))
            upd = data.get("updated", "")
            if upd:
                age = (_dt.date.today() - _dt.date.fromisoformat(upd)).days
                stale = age > 7
            if not stale and data.get("symbols"):
                return data["symbols"]
    except Exception:
        pass
    if stale:
        refresh_swing_universe()
    try:
        data = _json.load(open(path))
        if data.get("symbols"):
            return data["symbols"]
    except Exception:
        pass
    logger.warning("swing_universe.json unavailable — falling back to STOCK_UNIVERSE")
    return list(config.STOCK_UNIVERSE)
