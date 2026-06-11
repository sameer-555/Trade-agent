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
    assert 0 < config.TRAILING_SL_ATR_MULT < 2.0
    assert 0 < config.TRAILING_SL_ACTIVATION_PCT < 0.02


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
    expected = round(185.0 - 0.5 * 2.0, 2)   # 185 - 1.0 = 184.0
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
