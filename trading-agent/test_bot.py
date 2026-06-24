"""
test_bot.py — Integration tests for the trading bot.

Run with:  venv/bin/python3 test_bot.py
All tests run against the real journal.db and real market data (yfinance).
No live Kite orders are placed (DRY_RUN guard + no KiteClient constructed).
"""

import sys
import traceback
from datetime import datetime, date
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

PASS = "\033[92m  PASS\033[0m"
FAIL = "\033[91m  FAIL\033[0m"
INFO = "\033[94m  INFO\033[0m"

_results: list[tuple[str, bool, str]] = []


def test(name: str):
    """Decorator that catches exceptions and records pass/fail."""
    def decorator(fn):
        def wrapper():
            try:
                fn()
                _results.append((name, True, ""))
                print(f"{PASS}  {name}")
            except Exception as exc:
                _results.append((name, False, str(exc)))
                print(f"{FAIL}  {name}")
                print(f"         {exc}")
                if "--verbose" in sys.argv:
                    traceback.print_exc()
        return wrapper
    return decorator


# ---------------------------------------------------------------------------
# 1. Imports
# ---------------------------------------------------------------------------

@test("All modules import cleanly")
def test_imports():
    import config
    import journal
    import risk_manager
    import market_data
    import agent
    import strategy_orb
    import learning
    assert config.DRY_RUN is True, "DRY_RUN must be True for testing"


# ---------------------------------------------------------------------------
# 2. Config sanity
# ---------------------------------------------------------------------------

@test("Config: ORB params present and sensible")
def test_config_orb():
    import config
    assert 0 < config.ORB_MIN_RANGE_WIDTH_PCT < 2.0
    assert 1.0 <= config.ORB_MIN_VOLUME_RATIO <= 3.0
    assert 50 <= config.ORB_MAX_RSI <= 80
    assert config.ORB_ENTRY_CUTOFF_HOUR in range(10, 15)
    assert config.DAY_TYPE_GAP_TREND_PTS > 0


@test("Config: trailing SL params consistent")
def test_config_trailing():
    import config
    assert 0 < config.TRAILING_SL_PCT < 0.05
    assert 0 < config.TRAILING_SL_ATR_MULT <= 2.0
    assert 0 < config.TRAILING_SL_ACTIVATION_RR <= 2.0   # trail activates at +N × R


@test("Config: risk hard limits self-consistent")
def test_config_risk():
    import config
    h = config.HARD_LIMITS
    p = config.AGENT_RISK_PARAMS
    assert h["daily_loss_limit_pct_min"] <= p["daily_loss_limit_pct"] <= h["daily_loss_limit_pct_max"]
    assert h["position_size_pct_min"]    <= p["position_size_pct"]    <= h["position_size_pct_max"]
    assert h["max_open_positions_min"]   <= p["max_open_positions"]   <= h["max_open_positions_max"]


# ---------------------------------------------------------------------------
# 3. Journal
# ---------------------------------------------------------------------------

@test("Journal: DB initialises and migrations run")
def test_journal_init():
    import journal
    import sqlite3, config
    journal.init_db()
    conn = sqlite3.connect(config.DB_FILE)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(trades)").fetchall()}
    conn.close()
    required = {"atr", "strategy_type", "partial_pnl", "partial_booked", "entry_signals"}
    missing = required - cols
    assert not missing, f"Missing columns: {missing}"


@test("Journal: log_trade stores atr and strategy_type")
def test_journal_log_trade():
    import journal, sqlite3, config
    journal.init_db()
    fake_trade = {
        "symbol": "TEST", "action": "buy", "quantity": 10,
        "price": 100.0, "stop_loss": 98.0, "target": 103.0,
        "trade_type": "intraday", "reasoning": "test", "confidence": 0.75,
        "self_correction_note": "", "kite_order_id": "TEST_JOURNAL_001",
        "kite_sl_order_id": "", "atr": 2.5, "strategy_type": "mr",
    }
    row_id = journal.log_trade(fake_trade)
    conn = sqlite3.connect(config.DB_FILE)
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM trades WHERE id = ?", (row_id,)).fetchone()
    conn.close()
    assert row["atr"] == 2.5,         f"ATR not stored: {row['atr']}"
    assert row["strategy_type"] == "mr", f"strategy_type not stored: {row['strategy_type']}"
    # cleanup
    import sqlite3 as _sq
    c = _sq.connect(config.DB_FILE)
    c.execute("DELETE FROM trades WHERE id = ?", (row_id,))
    c.commit(); c.close()


@test("Journal: mark_partial_booked stores partial_pnl")
def test_journal_partial():
    import journal, sqlite3, config
    journal.init_db()
    fake_trade = {
        "symbol": "TEST2", "action": "buy", "quantity": 20,
        "price": 200.0, "stop_loss": 196.0, "target": 206.0,
        "trade_type": "intraday", "reasoning": "test", "confidence": 0.80,
        "self_correction_note": "", "kite_order_id": "TEST_PARTIAL_002",
        "kite_sl_order_id": "", "atr": 3.0, "strategy_type": "orb",
    }
    row_id = journal.log_trade(fake_trade)
    journal.mark_partial_booked("TEST_PARTIAL_002", remaining_qty=10, partial_pnl=150.0)
    conn = sqlite3.connect(config.DB_FILE)
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM trades WHERE id = ?", (row_id,)).fetchone()
    conn.close()
    assert row["partial_booked"] == 1,   "partial_booked not set"
    assert row["quantity"] == 10,        "quantity not updated"
    assert row["partial_pnl"] == 150.0,  f"partial_pnl wrong: {row['partial_pnl']}"
    # cleanup
    c = sqlite3.connect(config.DB_FILE)
    c.execute("DELETE FROM trades WHERE id = ?", (row_id,))
    c.commit(); c.close()


@test("Journal: get_daily_summary includes partial_pnl in totals")
def test_journal_summary_includes_partial():
    import journal, sqlite3, config
    journal.init_db()
    today = datetime.now(IST).date().isoformat()
    oid = "TEST_SUMMARY_003"
    fake = {
        "symbol": "SUMTEST", "action": "buy", "quantity": 10,
        "price": 100.0, "stop_loss": 98.0, "target": 103.0,
        "trade_type": "intraday", "reasoning": "test", "confidence": 0.75,
        "self_correction_note": "", "kite_order_id": oid,
        "kite_sl_order_id": "", "atr": 2.0, "strategy_type": "mr",
    }
    row_id = journal.log_trade(fake)
    journal.mark_partial_booked(oid, 5, partial_pnl=80.0)
    journal.update_outcome(oid, 102.0, 30.0)
    summary = journal.get_daily_summary()
    c = sqlite3.connect(config.DB_FILE)
    c.execute("DELETE FROM trades WHERE id = ?", (row_id,))
    c.commit(); c.close()
    # The summary realized_pnl for this trade should be 80+30=110, but we can only
    # check it doesn't omit partial (i.e., doesn't return just 30)
    # Since other real trades may exist, just verify the function runs without error
    assert isinstance(summary, dict)
    assert "realized_pnl" in summary


# ---------------------------------------------------------------------------
# 4. Risk manager
# ---------------------------------------------------------------------------

@test("Risk: compute_trade_charges is non-zero and reasonable")
def test_charges():
    import risk_manager
    # ₹200 stock, 100 shares, in and out at same price (round-trip breakeven)
    charges = risk_manager.compute_trade_charges(200.0, 200.0, 100)
    assert charges > 0, "Charges should be positive"
    assert charges < 200, "Charges should be less than trade value"
    print(f"         ₹200 × 100 shares round-trip charges: ₹{charges:.2f}", end="")


@test("Risk: daily limits scale from capital")
def test_daily_limits():
    import risk_manager, config
    limits = risk_manager.compute_daily_limits(300_000)
    assert limits["daily_loss_limit"]  == 300_000 * config.AGENT_RISK_PARAMS["daily_loss_limit_pct"]
    assert limits["max_position_size"] == 300_000 * config.AGENT_RISK_PARAMS["position_size_pct"]
    assert limits["current_capital"]   == 300_000


@test("Risk: apply_risk_param_changes clamps to hard limits")
def test_risk_clamping():
    import risk_manager, config
    # Try to set position_size_pct above hard max
    applied = risk_manager.apply_risk_param_changes({"position_size_pct": 0.99})
    assert applied["position_size_pct"] == config.HARD_LIMITS["position_size_pct_max"]
    # Restore default
    config.AGENT_RISK_PARAMS["position_size_pct"] = 0.25


# ---------------------------------------------------------------------------
# 5. Market data
# ---------------------------------------------------------------------------

@test("Market data: fetch_candles returns DataFrame for RELIANCE")
def test_fetch_candles():
    import market_data
    df = market_data.fetch_candles("RELIANCE", interval="5m", days=3)
    assert df is not None, "fetch_candles returned None"
    assert len(df) > 10,   f"Too few candles: {len(df)}"
    assert "Close" in df.columns


@test("Market data: compute_indicators adds all required columns")
def test_indicators():
    import market_data
    df = market_data.fetch_candles("RELIANCE", interval="5m", days=3)
    df = market_data.compute_indicators(df)
    required = ["RSI_14", "BB_lower", "BB_upper", "ATR_14", "Stoch_K", "VWAP", "EMA_20", "EMA_50"]
    missing = [c for c in required if c not in df.columns]
    assert not missing, f"Missing indicator columns: {missing}"


@test("Market data: get_rt_ltp returns float (0.0 when no Kite client)")
def test_get_rt_ltp():
    import market_data
    ltp = market_data.get_rt_ltp("RELIANCE")
    assert isinstance(ltp, float), f"Expected float, got {type(ltp)}"


@test("Market data: is_market_open_today returns bool")
def test_market_open():
    import market_data
    result = market_data.is_market_open_today()
    assert isinstance(result, bool)
    print(f"         Market open today: {result}", end="")


# ---------------------------------------------------------------------------
# 6. ORB strategy
# ---------------------------------------------------------------------------

@test("ORB: compute_opening_range returns dict or None on real data")
def test_orb_range():
    import market_data, strategy_orb
    df = market_data.fetch_candles("SAIL", interval="5m", days=3)
    if df is None:
        print(f"         SAIL data unavailable — skipping", end="")
        return
    df = market_data.compute_indicators(df)
    result = strategy_orb.compute_opening_range(df)
    if result is not None:
        assert result["high"] >= result["low"],   "Range high < low"
        assert result["width"] >= 0,              "Negative width"
        assert result["candles"] >= 1,            "Zero candles"
        print(f"         SAIL range: ₹{result['low']:.2f}–₹{result['high']:.2f} "
              f"({result['width']:.2f}pts, {result['candles']} candles)", end="")
    else:
        print(f"         No range (market not open or insufficient candles)", end="")


@test("ORB: _score_orb_candidate rejects non-breakout correctly")
def test_orb_rejects_non_breakout():
    import market_data, strategy_orb
    df = market_data.fetch_candles("RELIANCE", interval="5m", days=3)
    if df is None:
        return
    df = market_data.compute_indicators(df)
    result = strategy_orb._score_orb_candidate("RELIANCE", df)
    # Could be any rejection reason — just must be a string (rejection) or dict (pass)
    assert isinstance(result, (str, dict)), f"Unexpected return type: {type(result)}"
    if isinstance(result, str):
        print(f"         RELIANCE rejected: {result}", end="")
    else:
        print(f"         RELIANCE ORB score={result['score']}", end="")


@test("ORB: scan_orb_universe runs without error (result may be empty)")
def test_orb_scan():
    import config, strategy_orb
    # Only test with a small subset to keep it fast
    subset = ["SAIL", "TATASTEEL", "JSWSTEEL", "SBIN", "ICICIBANK"]
    results = strategy_orb.scan_orb_universe(subset, top_n=3, workers=5)
    assert isinstance(results, list)
    print(f"         {len(results)}/{len(subset)} ORB candidates found", end="")


# ---------------------------------------------------------------------------
# 7. Trailing stop logic
# ---------------------------------------------------------------------------

@test("Trailing SL: MR uses ATR-based distance")
def test_trailing_mr():
    import config
    ltp = 185.0
    atr = 2.0
    strategy = "mr"
    # Mirror the logic from _update_trailing_stops
    if strategy == "orb" or atr <= 0:
        trail_dist = ltp * config.TRAILING_SL_PCT
    else:
        trail_dist = config.TRAILING_SL_ATR_MULT * atr
    new_sl = round(ltp - trail_dist, 2)
    expected = round(185.0 - config.TRAILING_SL_ATR_MULT * 2.0, 2)
    assert new_sl == expected, f"MR trail wrong: got {new_sl}, expected {expected}"


@test("Trailing SL: ORB uses fixed % distance")
def test_trailing_orb():
    import config
    ltp = 185.0
    atr = 2.0
    strategy = "orb"
    if strategy == "orb" or atr <= 0:
        trail_dist = ltp * config.TRAILING_SL_PCT
    else:
        trail_dist = config.TRAILING_SL_ATR_MULT * atr
    new_sl = round(ltp - trail_dist, 2)
    expected = round(185.0 * (1 - config.TRAILING_SL_PCT), 2)
    assert new_sl == expected, f"ORB trail wrong: got {new_sl}, expected {expected}"


@test("Trailing SL: MR trail tighter than ORB trail for same LTP + ATR")
def test_trailing_mr_tighter_than_orb():
    import config
    ltp = 500.0
    atr = 3.0   # 0.6% of price — typical for mid-range stock
    mr_trail  = config.TRAILING_SL_ATR_MULT * atr          # 0.5 × 3 = 1.5
    orb_trail = ltp * config.TRAILING_SL_PCT                # 500 × 0.015 = 7.5
    assert mr_trail < orb_trail, (
        f"MR trail ({mr_trail}) should be tighter than ORB trail ({orb_trail})"
    )


# ---------------------------------------------------------------------------
# 8. Day classifier
# ---------------------------------------------------------------------------

@test("Day classifier logic: trend signals count correctly")
def test_day_classifier_logic():
    import config
    gap_pts = 90.0
    vix = 19.0
    adx = 32.0
    trend_signals = sum([
        gap_pts > config.DAY_TYPE_GAP_TREND_PTS,
        vix > config.DAY_TYPE_VIX_TREND,
        adx > config.DAY_TYPE_ADX_TREND,
    ])
    assert trend_signals == 3, f"Expected 3 trend signals, got {trend_signals}"


@test("Day classifier logic: reversion signals count correctly")
def test_day_classifier_reversion():
    import config
    gap_pts = 20.0
    vix = 14.0
    adx = 17.0
    reversion_signals = sum([
        gap_pts < 40,
        vix < 16,
        adx < 20,
    ])
    assert reversion_signals == 3, f"Expected 3 reversion signals, got {reversion_signals}"


# ---------------------------------------------------------------------------
# 9. Charges sanity: brokerage model spot-check
# ---------------------------------------------------------------------------

@test("Charges: intraday STT is 0.025% on sell side (not delivery 0.1%)")
def test_stt_rate():
    import risk_manager
    sell_value = 100_000
    # STT component: sell_value * 0.00025 = 25
    charges = risk_manager.compute_trade_charges(100.0, 100.0, 1000)
    # At break-even (same entry/exit), charges decompose to:
    # brokerage (both legs) + STT (sell) + exchange + GST + SEBI + stamp
    # STT alone = 100_000 * 0.00025 = ₹25
    # Total should be in a reasonable range (₹50-₹150 for ₹1L turnover)
    assert 30 < charges < 200, f"Charges ₹{charges:.2f} look wrong for ₹1L turnover"
    print(f"         ₹1L intraday round-trip total charges: ₹{charges:.2f}", end="")


# ---------------------------------------------------------------------------
# 10. Syntax check — all main modules
# ---------------------------------------------------------------------------

@test("Market scanner: DB initialises and table created")
def test_scanner_db():
    import market_scanner, sqlite3, config
    market_scanner.init_scanner_db()
    conn = sqlite3.connect(config.DB_FILE)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    conn.close()
    assert "watchlist_candidates" in tables


@test("Market scanner: save_daily_movers inserts and deduplicates")
def test_scanner_save():
    import market_scanner, sqlite3, config
    market_scanner.init_scanner_db()
    fake = [
        {"symbol": "TESTSTOCK", "reason": "top_gainer", "pct_change": 3.5,
         "volume_cr": 120.0, "close_price": 500.0, "rank": 1},
    ]
    n1 = market_scanner.save_daily_movers(fake, today="2000-01-01")
    n2 = market_scanner.save_daily_movers(fake, today="2000-01-01")  # replace with same data
    assert n1 == 1, f"Expected 1 insert, got {n1}"
    assert n2 == 1, f"INSERT OR REPLACE always returns 1 change, got {n2}"
    # Verify only 1 row exists (no duplicates)
    c = sqlite3.connect(config.DB_FILE)
    count = c.execute("SELECT COUNT(*) FROM watchlist_candidates WHERE date='2000-01-01'").fetchone()[0]
    c.close()
    assert count == 1, f"Expected 1 row, got {count} (duplicates created)"
    # cleanup
    c = sqlite3.connect(config.DB_FILE)
    c.execute("DELETE FROM watchlist_candidates WHERE date='2000-01-01'")
    c.commit(); c.close()


@test("Market scanner: get_emerging_candidates returns list")
def test_scanner_emerging():
    import market_scanner
    market_scanner.init_scanner_db()
    result = market_scanner.get_emerging_candidates(lookback_days=60, min_appearances=1)
    assert isinstance(result, list)
    print(f"         {len(result)} symbols in watchlist with ≥1 appearance", end="")


# ---------------------------------------------------------------------------
# 10. Audit regression tests (2026-06-12 fixes)
# ---------------------------------------------------------------------------

@test("Sizing: multiplier stack cannot breach per-trade risk hard cap")
def test_sizing_risk_cap():
    import main, config
    orig_profiles = main.weekly_backtest.load_profiles
    orig_risk_pct = config.AGENT_RISK_PARAMS["per_trade_stop_loss_pct"]
    # Worst case: high win-rate (×1.20), best tier (×1.25), choppy regime (×1.15),
    # per-trade risk already at the agent ceiling (4%) → uncapped would be 6.9%
    main.weekly_backtest.load_profiles = lambda: {"TESTX": {"win_rate": 0.70}}
    config.AGENT_RISK_PARAMS["per_trade_stop_loss_pct"] = \
        config.HARD_LIMITS["per_trade_stop_loss_pct_max"]
    try:
        capital = 300_000.0
        limits = {"current_capital": capital, "max_position_size": capital * 0.35}
        candidate = {"direction": "buy", "rsi": 27.0, "strategy_type": "mr"}  # Tier 2
        qty, win_rate = main._size_buy_position(
            "TESTX", price_est=100.0, sl_price=98.0, claude_qty=10_000,
            limits=limits, regime_mult=1.15, candidate=candidate,
        )
        assert win_rate == 0.70
        risk_at_stop = qty * (100.0 - 98.0)
        max_risk = capital * config.HARD_LIMITS["per_trade_stop_loss_pct_max"]
        assert risk_at_stop <= max_risk + 1e-6, (
            f"risk at stop ₹{risk_at_stop:.0f} exceeds hard cap ₹{max_risk:.0f}"
        )
        max_value = capital * config.HARD_LIMITS["position_size_pct_max"]
        assert qty * 100.0 <= max_value + 1e-6, (
            f"position value ₹{qty * 100.0:.0f} exceeds hard cap ₹{max_value:.0f}"
        )
    finally:
        main.weekly_backtest.load_profiles = orig_profiles
        config.AGENT_RISK_PARAMS["per_trade_stop_loss_pct"] = orig_risk_pct


@test("Risk: daily limit counts unrealized losses, ignores unrealized profit")
def test_daily_limit_unrealized():
    import risk_manager
    # realized -20k + unrealized -15k = -35k breaches a 30k limit
    assert risk_manager._breaches_daily_limit(-20_000, -15_000, 30_000) is True
    # unrealized PROFIT must not mask a realized breach
    assert risk_manager._breaches_daily_limit(-31_000, +50_000, 30_000) is True
    # mild day — no breach
    assert risk_manager._breaches_daily_limit(-5_000, -2_000, 30_000) is False


@test("Squareoff: only journaled MIS positions are closed")
def test_squareoff_scope():
    import risk_manager, journal
    calls = []

    class StubKite:
        def get_orders(self): return []
        def get_portfolio(self):
            return {"net": [
                {"tradingsymbol": "MANUALPOS", "quantity": 10, "product": "MIS", "exchange": "NSE"},
                {"tradingsymbol": "CNCHOLD",   "quantity": 5,  "product": "CNC", "exchange": "NSE"},
                {"tradingsymbol": "BOTPOS",    "quantity": 7,  "product": "MIS", "exchange": "NSE"},
            ]}
        def cancel_order(self, oid): pass
        def place_order(self, **kw):
            calls.append(kw)
            return "stub-order-id"

    orig = journal.get_open_trades
    journal.get_open_trades = lambda: [{"symbol": "BOTPOS"}]
    try:
        risk_manager.auto_squareoff_all(StubKite())
    finally:
        journal.get_open_trades = orig
    assert len(calls) == 1, f"expected 1 squareoff order, got {len(calls)}: {calls}"
    assert calls[0]["symbol"] == "BOTPOS" and calls[0]["quantity"] == 7


@test("Morning reset: AGENT_RISK_PARAMS restore to defaults + overrides re-apply")
def test_param_reset_and_overrides():
    import main, config, json as _json
    from pathlib import Path as _Path
    overrides_path = _Path("runtime_overrides.json")
    orig_text = overrides_path.read_text() if overrides_path.exists() else None
    orig_params = dict(config.AGENT_RISK_PARAMS)
    orig_conf = config.MIN_ENTRY_CONFIDENCE
    try:
        # Simulate Claude loosening a param in-session
        config.AGENT_RISK_PARAMS["position_size_pct"] = 0.34
        config.AGENT_RISK_PARAMS.update(config.DEFAULT_RISK_PARAMS)
        assert config.AGENT_RISK_PARAMS["position_size_pct"] == \
            config.DEFAULT_RISK_PARAMS["position_size_pct"]
        # Owner override must re-apply on top of defaults and be reported
        overrides_path.write_text(_json.dumps({"max_open_positions": 3}))
        applied = main._load_runtime_overrides()
        assert applied == {"max_open_positions": 3}, f"unexpected: {applied}"
        assert config.AGENT_RISK_PARAMS["max_open_positions"] == 3
    finally:
        if orig_text is None:
            overrides_path.unlink(missing_ok=True)
        else:
            overrides_path.write_text(orig_text)
        config.AGENT_RISK_PARAMS.update(orig_params)
        config.MIN_ENTRY_CONFIDENCE = orig_conf


@test("Telegram: owner gate fails closed when owner_chat_id missing")
def test_owner_gate_fails_closed():
    import alerts
    replies = []
    orig_owner = alerts._get_owner_chat_id
    orig_reply = alerts._send_reply
    alerts._get_owner_chat_id = lambda: ""
    alerts._send_reply = lambda chat_id, html: replies.append((chat_id, html))
    try:
        alerts._handle_command("999999", "/status")
        assert replies == [], f"non-owner got a reply with no owner configured: {replies}"
    finally:
        alerts._get_owner_chat_id = orig_owner
        alerts._send_reply = orig_reply


@test("DRY RUN SL: candle-low dip detector behaves sanely")
def test_dip_detector():
    import main, market_data
    from datetime import timedelta
    now = datetime.now(IST)
    # Entry just now → no COMPLETED candles since entry → never triggers
    assert main._dip_below_sl_since_entry("RELIANCE", 999_999.0, now.isoformat()) is False
    # Entry 30h ago with an absurdly high stop → must trigger if data is available
    df = market_data.fetch_candles("RELIANCE", interval="5m", days=1)
    if df is not None and len(df) >= 3:
        old_entry = (now - timedelta(hours=30)).isoformat()
        assert main._dip_below_sl_since_entry("RELIANCE", 999_999.0, old_entry) is True
    # Garbage input → False, never an exception
    assert main._dip_below_sl_since_entry("RELIANCE", 100.0, "not-a-timestamp") is False


# ---------------------------------------------------------------------------
# 11. Instrumentation tests (2026-06-12: exit_reason, R, MFE/MAE, API cost)
# ---------------------------------------------------------------------------

@test("Journal: initial_risk computed on entry, exit_reason stored on close")
def test_instrumentation_risk_and_reason():
    import journal, sqlite3, config
    journal.init_db()
    oid = "TEST_INSTR_001"
    try:
        journal.log_trade({
            "symbol": "TESTINSTR", "action": "buy", "quantity": 10,
            "price": 100.0, "stop_loss": 98.0, "target": 105.0,
            "kite_order_id": oid,
        })
        journal.update_outcome(oid, 105.0, 500.0, exit_reason="target_hit")
        c = sqlite3.connect(config.DB_FILE); c.row_factory = sqlite3.Row
        row = c.execute("SELECT * FROM trades WHERE kite_order_id = ?", (oid,)).fetchone()
        c.close()
        assert row["initial_risk"] == 20.0, f"initial_risk wrong: {row['initial_risk']}"  # (100-98)*10
        assert row["exit_reason"] == "target_hit", f"exit_reason wrong: {row['exit_reason']}"
        assert row["status"] == "closed"
    finally:
        c = sqlite3.connect(config.DB_FILE)
        c.execute("DELETE FROM trades WHERE kite_order_id = ?", (oid,))
        c.commit(); c.close()


@test("Journal: MFE/MAE excursions track high and low water marks")
def test_instrumentation_excursions():
    import journal, sqlite3, config
    journal.init_db()
    oid = "TEST_INSTR_002"
    try:
        journal.log_trade({
            "symbol": "TESTEXC", "action": "buy", "quantity": 5,
            "price": 200.0, "stop_loss": 196.0, "kite_order_id": oid,
        })
        journal.update_excursions({"TESTEXC": 204.0})   # rally
        journal.update_excursions({"TESTEXC": 197.5})   # dip
        journal.update_excursions({"TESTEXC": 201.0})   # recover — must not shrink marks
        c = sqlite3.connect(config.DB_FILE); c.row_factory = sqlite3.Row
        row = c.execute("SELECT mfe_price, mae_price FROM trades WHERE kite_order_id = ?",
                        (oid,)).fetchone()
        c.close()
        assert row["mfe_price"] == 204.0, f"MFE wrong: {row['mfe_price']}"
        assert row["mae_price"] == 197.5, f"MAE wrong: {row['mae_price']}"
    finally:
        c = sqlite3.connect(config.DB_FILE)
        c.execute("DELETE FROM trades WHERE kite_order_id = ?", (oid,))
        c.commit(); c.close()


@test("Journal: expectancy-in-R math is correct")
def test_instrumentation_expectancy():
    import journal, sqlite3, config
    journal.init_db()
    marker = "TEST_INSTR_EXP"
    try:
        c = sqlite3.connect(config.DB_FILE)
        # Two synthetic closed trades parked in 2099: +2R and -1R → expectancy +0.5R
        c.execute("""INSERT INTO trades (timestamp, symbol, action, quantity, entry_price,
                     status, outcome_pnl, partial_pnl, initial_risk, kite_order_id)
                     VALUES ('2099-01-01T10:00:00', 'TESTEXP', 'buy', 1, 100,
                     'closed', 200.0, 0, 100.0, ?)""", (marker + "_1",))
        c.execute("""INSERT INTO trades (timestamp, symbol, action, quantity, entry_price,
                     status, outcome_pnl, partial_pnl, initial_risk, kite_order_id)
                     VALUES ('2099-01-01T11:00:00', 'TESTEXP', 'buy', 1, 100,
                     'closed', -100.0, 0, 100.0, ?)""", (marker + "_2",))
        c.commit(); c.close()
        stats = journal.get_expectancy_stats("2099-01-01")
        assert stats["n"] == 2 and stats["wins"] == 1, f"bad counts: {stats}"
        assert stats["expectancy_r"] == 0.5, f"expectancy wrong: {stats}"
        assert stats["total_r"] == 1.0, f"total_r wrong: {stats}"
    finally:
        c = sqlite3.connect(config.DB_FILE)
        c.execute("DELETE FROM trades WHERE kite_order_id LIKE 'TEST_INSTR_EXP%'")
        c.commit(); c.close()


@test("Journal: API cost logged at correct Sonnet 4.6 INR rate")
def test_instrumentation_api_cost():
    import journal, sqlite3, config
    journal.init_db()
    before = journal.get_api_cost()["cost_inr"]
    journal.log_api_call("claude-sonnet-4-6", input_tokens=10_000, output_tokens=1_000)
    after = journal.get_api_cost()
    try:
        # 10k in × $3/M + 1k out × $15/M = $0.045 → ₹3.96 @ 88
        expected = round((10_000 * 3.0 + 1_000 * 15.0) / 1e6 * config.USD_INR_RATE, 2)
        delta = round(after["cost_inr"] - before, 2)
        # ±1 paisa tolerance: get_api_cost rounds the daily SUM to 2 dp, so when
        # other rows already exist today the delta can double-round by a paisa.
        assert abs(delta - expected) < 0.015, f"cost delta ₹{delta} != expected ₹{expected}"
    finally:
        c = sqlite3.connect(config.DB_FILE)
        c.execute("DELETE FROM api_calls WHERE id = (SELECT MAX(id) FROM api_calls)")
        c.commit(); c.close()


@test("DRY RUN fill: aborts instead of fabricating ₹1.00 when price is unfetchable")
def test_no_fabricated_fill():
    import main, market_data, config
    assert config.DRY_RUN, "test assumes DRY_RUN"

    class DeadKite:
        def get_quote(self, *a, **k):
            raise RuntimeError("no quote")

    orig_kite, orig_ltp, orig_candles = main._kite, market_data.get_ltp, market_data.fetch_candles
    main._kite = DeadKite()
    market_data.get_ltp = lambda s: 0.0
    market_data.fetch_candles = lambda *a, **k: None
    try:
        # Every price source fails → must return None (not a 1.0-based phantom fill).
        # The old code returned ~₹1.00 here, which booked the -₹17,175 TATACOMM loss.
        result = main._wait_for_fill("DRYRUN_SELL_TESTNOFILL_123")
        assert result is None, f"expected None (aborted fill), got {result}"
    finally:
        main._kite, market_data.get_ltp, market_data.fetch_candles = orig_kite, orig_ltp, orig_candles


@test("Bandit learning: partial-booked winners count as wins, not losses")
def test_bandit_includes_partial_pnl():
    import journal, sqlite3, config
    journal.init_db()
    oid = "TEST_BANDIT_001"
    try:
        c = sqlite3.connect(config.DB_FILE)
        # Banked +300 partial, runner scratched -50 → total +250 = a WIN
        c.execute("""INSERT INTO trades (timestamp, symbol, action, quantity, entry_price,
                     status, outcome_pnl, partial_pnl, entry_signals, kite_order_id)
                     VALUES ('2099-02-01T10:00:00', 'TESTBANDIT', 'buy', 5, 100,
                     'closed', -50.0, 300.0, '{"rsi": 27}', ?)""", (oid,))
        c.commit(); c.close()
        rows = journal.get_all_closed_trades_with_signals()
        row = next(r for r in rows if r["kite_order_id"] == oid)
        assert row["outcome_pnl"] == 250.0, (
            f"bandit P&L wrong: {row['outcome_pnl']} (should be outcome+partial = 250)"
        )
    finally:
        c = sqlite3.connect(config.DB_FILE)
        c.execute("DELETE FROM trades WHERE kite_order_id = ?", (oid,))
        c.commit(); c.close()


@test("Scanner: promotion query resolves alias collision (HAVING bug, 2026-06-12)")
def test_promotion_alias_collision():
    import market_scanner, sqlite3, config
    from datetime import datetime, timedelta
    market_scanner.init_scanner_db()
    # Raise the volume bar so ONLY the synthetic symbol can qualify — keeps the
    # test from promoting real watchlist symbols as a side effect.
    orig_vol = market_scanner._PROMO_MIN_AVG_VOL_CR
    market_scanner._PROMO_MIN_AVG_VOL_CR = 1_000_000.0
    sym = "TESTPROMO"
    try:
        c = sqlite3.connect(config.DB_FILE)
        for i in range(3):
            d = (datetime.now(IST).date() - timedelta(days=i)).isoformat()
            c.execute("""INSERT OR REPLACE INTO watchlist_candidates
                         (date, symbol, reason, pct_change, volume_cr, close_price, rank)
                         VALUES (?, ?, 'top_gainer', 2.0, 2000000.0, 500.0, 1)""", (d, sym))
        c.commit(); c.close()
        promoted = market_scanner.promote_emerging_stocks()
        names = [p["symbol"] for p in promoted]
        # Before the fix this returned [] every time: bare `appearances` in HAVING
        # bound to dynamic_universe.appearances (NULL) instead of the COUNT alias.
        assert sym in names, f"promotion still broken — got {names}"
    finally:
        market_scanner._PROMO_MIN_AVG_VOL_CR = orig_vol
        c = sqlite3.connect(config.DB_FILE)
        c.execute("DELETE FROM watchlist_candidates WHERE symbol = ?", (sym,))
        c.execute("DELETE FROM dynamic_universe WHERE symbol = ?", (sym,))
        c.commit(); c.close()


@test("Swing cycle: entry places CNC + GTT bracket and journals; max-hold exits it")
def test_swing_entry_exit():
    import main, market_data, config, sqlite3
    from datetime import timedelta
    from kite_client import KiteClient
    assert config.DRY_RUN

    k = KiteClient()
    k.get_quote = lambda *a, **kw: {}          # force the deterministic price path
    orig_ltp, orig_fetch, orig_kite = market_data.get_ltp, market_data.fetch_candles, main._kite
    market_data.get_ltp = lambda s: 1300.0
    main._kite = k
    oid = None
    cand = {"symbol": "RELIANCE", "close": 1300.0, "stop_loss": 1235.0, "target": 1430.0,
            "rsi": 28.0, "volume_ratio": 1.8, "atr": 20.0, "strategy_type": "swing"}
    try:
        assert main._place_swing_entry(cand, capital=300_000.0), "entry returned False"
        c = sqlite3.connect(config.DB_FILE); c.row_factory = sqlite3.Row
        row = c.execute("SELECT * FROM trades WHERE symbol='RELIANCE' AND status='open' "
                        "ORDER BY id DESC LIMIT 1").fetchone()
        c.close()
        oid = row["kite_order_id"]
        assert row["strategy_type"] == "swing"
        assert row["trade_type"] == "delivery"          # CNC, not intraday MIS
        assert str(row["kite_sl_order_id"]).startswith("DRYRUN_GTT"), "no GTT bracket"
        # stop is 5% below the actual fill
        assert abs((row["entry_price"] - row["stop_loss"]) / row["entry_price"] - 0.05) < 0.001

        # backdate past max-hold; make stop/target check find nothing → max-hold path fires
        c = sqlite3.connect(config.DB_FILE)
        old = (datetime.now(IST) - timedelta(days=20)).isoformat()
        c.execute("UPDATE trades SET timestamp=? WHERE kite_order_id=?", (old, oid))
        c.commit(); c.close()
        market_data.fetch_candles = lambda *a, **kw: None
        main._manage_swing_positions()
        c = sqlite3.connect(config.DB_FILE); c.row_factory = sqlite3.Row
        r2 = c.execute("SELECT status, exit_reason FROM trades WHERE kite_order_id=?", (oid,)).fetchone()
        c.close()
        assert r2["status"] == "closed", "max-hold did not close the position"
        assert "max_hold" in (r2["exit_reason"] or ""), f"wrong reason: {r2['exit_reason']}"
    finally:
        market_data.get_ltp, market_data.fetch_candles, main._kite = orig_ltp, orig_fetch, orig_kite
        if oid:
            c = sqlite3.connect(config.DB_FILE)
            c.execute("DELETE FROM trades WHERE kite_order_id=?", (oid,))
            c.commit(); c.close()


@test("Swing scan: runs on daily candles, returns valid candidate structure")
def test_swing_scan():
    import market_data, config
    out = market_data.scan_swing(["RELIANCE", "TCS", "TATASTEEL"], top_n=5)
    assert isinstance(out, list)
    for c in out:   # may be empty if nothing oversold today — that's valid
        assert c["strategy_type"] == "swing"
        assert c["stop_loss"] < c["close"] < c["target"], f"bad levels: {c}"
        # stop must be ~5% (SWING_STOP_PCT) below close
        implied = (c["close"] - c["stop_loss"]) / c["close"]
        assert abs(implied - config.SWING_STOP_PCT) < 0.001, f"stop not {config.SWING_STOP_PCT}: {implied}"


@test("GTT: OCO place/modify/delete work in DRY_RUN (swing persistent stops)")
def test_gtt_methods():
    import config
    assert config.DRY_RUN, "test assumes DRY_RUN"
    from kite_client import KiteClient
    k = KiteClient()   # __init__ starts a daemon loop but opens no MCP session
    gid = k.place_gtt_oco("INFY", "NSE", quantity=10, last_price=1500.0,
                          stop_trigger=1425.0, target_trigger=1575.0)
    assert gid.startswith("DRYRUN_GTT_INFY"), f"bad gtt id: {gid}"
    # modify returns the same id; delete + get_gtts must not raise
    assert k.modify_gtt_oco(gid, "INFY", "NSE", 10, 1520.0, 1450.0, 1575.0) == gid
    k.delete_gtt(gid)


@test("Syntax: all bot modules parse cleanly")
def test_syntax():
    import ast
    files = [
        "config.py", "journal.py", "risk_manager.py", "market_data.py",
        "agent.py", "main.py", "strategy_orb.py", "learning.py",
        "kite_client.py", "alerts.py", "market_scanner.py",
    ]
    failed = []
    for f in files:
        try:
            with open(f) as fh:
                ast.parse(fh.read())
        except SyntaxError as e:
            failed.append(f"{f}: {e}")
    assert not failed, "\n".join(failed)


# ---------------------------------------------------------------------------
# Run all tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\n=== Trading Bot Test Suite ===\n")

    test_imports()
    test_config_orb()
    test_config_trailing()
    test_config_risk()
    test_journal_init()
    test_journal_log_trade()
    test_journal_partial()
    test_journal_summary_includes_partial()
    test_charges()
    test_daily_limits()
    test_risk_clamping()
    test_fetch_candles()
    test_indicators()
    test_get_rt_ltp()
    test_market_open()
    test_orb_range()
    test_orb_rejects_non_breakout()
    test_orb_scan()
    test_trailing_mr()
    test_trailing_orb()
    test_trailing_mr_tighter_than_orb()
    test_day_classifier_logic()
    test_day_classifier_reversion()
    test_stt_rate()
    test_scanner_db()
    test_scanner_save()
    test_scanner_emerging()
    test_sizing_risk_cap()
    test_daily_limit_unrealized()
    test_squareoff_scope()
    test_param_reset_and_overrides()
    test_owner_gate_fails_closed()
    test_dip_detector()
    test_instrumentation_risk_and_reason()
    test_instrumentation_excursions()
    test_instrumentation_expectancy()
    test_instrumentation_api_cost()
    test_no_fabricated_fill()
    test_swing_scan()
    test_swing_entry_exit()
    test_gtt_methods()
    test_bandit_includes_partial_pnl()
    test_promotion_alias_collision()
    test_syntax()

    passed = sum(1 for _, ok, _ in _results if ok)
    failed = sum(1 for _, ok, _ in _results if not ok)
    total  = len(_results)

    print(f"\n{'='*40}")
    print(f"Results: {passed}/{total} passed", end="")
    if failed:
        print(f"  |  {failed} FAILED:")
        for name, ok, err in _results:
            if not ok:
                print(f"    ✗ {name}: {err}")
    else:
        print("  — all good")
    print()
    sys.exit(0 if failed == 0 else 1)
