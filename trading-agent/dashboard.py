"""
dashboard.py — Live trading bot monitoring dashboard.
Reads from journal.db, bot_state.json, market_briefing.json, signal_weights.json.
Run: python3 dashboard.py  →  http://localhost:5050
"""

import json
import sqlite3
from datetime import datetime, date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from flask import Flask, jsonify

app = Flask(__name__)
IST = ZoneInfo("Asia/Kolkata")

BASE = Path(__file__).parent
DB  = BASE / "journal.db"

CLEAN_START = date(2026, 6, 12)
CAPITAL     = 300_000.0
DAILY_LIMIT = 0.10  # 10%


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _db():
    conn = sqlite3.connect(DB, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=2000")
    return conn


def _read(name: str) -> dict:
    p = BASE / name
    try:
        return json.loads(p.read_text()) if p.exists() else {}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------

@app.route("/api/status")
def api_status():
    state   = _read("bot_state.json")
    ovr     = _read("runtime_overrides.json")
    weights = _read("signal_weights.json")

    # Is the bot "live" — last cycle within 15 min?
    bot_alive = False
    last_cycle = state.get("last_cycle_ist", "")
    if last_cycle:
        try:
            lc = datetime.fromisoformat(last_cycle)
            bot_alive = (datetime.now(IST) - lc).total_seconds() < 900
        except Exception:
            pass

    return jsonify({
        "bot_alive":        bot_alive,
        "last_cycle":       last_cycle,
        "day_type":         state.get("day_type", "—"),
        "date":             state.get("date", "—"),
        "morning_reset":    state.get("morning_reset_done", False),
        "learning_done":    state.get("learning_done", False),
        "overrides":        ovr,
        "signal_weights":   weights,
    })


@app.route("/api/today")
def api_today():
    today_ist = datetime.now(IST).date().isoformat()
    conn = _db()

    # Compute realized P&L directly from trades table (ground truth).
    # daily_pnl can have stale/replayed entries from old dates so we don't trust it.
    closed_row = conn.execute(
        """SELECT COALESCE(SUM(outcome_pnl + COALESCE(partial_pnl, 0)), 0) AS realized,
                  COUNT(*) AS cnt
           FROM trades
           WHERE status = 'closed'
             AND date(exit_timestamp) = ?""",
        (today_ist,)
    ).fetchone()

    open_trades = conn.execute(
        "SELECT id, symbol, action, quantity, entry_price, stop_loss, target, "
        "       strategy_type, timestamp, confidence, current_sl_price, atr, partial_pnl "
        "FROM trades WHERE status = 'open' ORDER BY id DESC"
    ).fetchall()

    # halted flag still comes from daily_pnl (only thing we trust from it)
    halted_row = conn.execute(
        "SELECT halted FROM daily_pnl WHERE date = ?", (today_ist,)
    ).fetchone()

    conn.close()

    realized   = closed_row["realized"] if closed_row else 0.0
    cnt        = closed_row["cnt"] if closed_row else 0
    halted     = bool(halted_row["halted"]) if halted_row else False
    daily_lim  = CAPITAL * DAILY_LIMIT
    used_pct   = abs(min(realized, 0)) / daily_lim * 100

    return jsonify({
        "realized_pnl":    round(realized, 2),
        "unrealized_pnl":  0.0,   # computed from open positions if needed
        "trades_count":    cnt,
        "halted":          halted,
        "daily_limit":     daily_lim,
        "daily_used_pct":  min(used_pct, 100),
        "open_positions":  [dict(r) for r in open_trades],
    })


@app.route("/api/trades")
def api_trades():
    conn = _db()
    rows = conn.execute(
        "SELECT id, timestamp, symbol, action, quantity, entry_price, exit_price, "
        "       outcome_pnl, partial_pnl, strategy_type, confidence, exit_reason, "
        "       initial_risk, mfe_price, mae_price, status "
        "FROM trades WHERE status = 'closed' ORDER BY id DESC LIMIT 20"
    ).fetchall()
    conn.close()

    trades = []
    for r in rows:
        d = dict(r)
        # R-multiple
        if d.get("initial_risk") and d["initial_risk"] > 0 and d.get("outcome_pnl") is not None:
            d["r_multiple"] = round(d["outcome_pnl"] / d["initial_risk"], 2)
        else:
            d["r_multiple"] = None
        trades.append(d)

    return jsonify(trades)


@app.route("/api/history")
def api_history():
    conn = _db()
    rows = conn.execute(
        "SELECT date, realized_pnl, unrealized_pnl, trades_count, halted "
        "FROM daily_pnl ORDER BY date ASC"
    ).fetchall()
    conn.close()

    history = [dict(r) for r in rows]
    # Cumulative PnL
    cumulative = 0.0
    for h in history:
        cumulative += h["realized_pnl"]
        h["cumulative_pnl"] = round(cumulative, 2)
    return jsonify(history)


@app.route("/api/briefing")
def api_briefing():
    b = _read("market_briefing.json")
    return jsonify(b)


@app.route("/api/killcriteria")
def api_killcriteria():
    conn = _db()
    rows = conn.execute(
        "SELECT outcome_pnl, initial_risk, exit_reason "
        "FROM trades WHERE status='closed' AND date(timestamp) >= ?",
        (CLEAN_START.isoformat(),)
    ).fetchall()
    conn.close()

    total  = len(rows)
    wins   = sum(1 for r in rows if r["outcome_pnl"] and r["outcome_pnl"] > 0)
    losses = total - wins

    r_mults = []
    for r in rows:
        if r["initial_risk"] and r["initial_risk"] > 0 and r["outcome_pnl"] is not None:
            r_mults.append(r["outcome_pnl"] / r["initial_risk"])

    expectancy = round(sum(r_mults) / len(r_mults), 3) if r_mults else 0.0

    exit_reasons: dict = {}
    for r in rows:
        k = r["exit_reason"] or "unknown"
        exit_reasons[k] = exit_reasons.get(k, 0) + 1

    return jsonify({
        "clean_start":   CLEAN_START.isoformat(),
        "total":         total,
        "target_trades": 150,
        "wins":          wins,
        "losses":        losses,
        "win_rate":      round(wins / total * 100, 1) if total else 0,
        "expectancy_r":  expectancy,
        "target_r":      0.0,
        "exit_reasons":  exit_reasons,
        "total_pnl":     round(sum(r["outcome_pnl"] for r in rows if r["outcome_pnl"]), 2),
    })


# ---------------------------------------------------------------------------
# Main HTML page
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return HTML

# ---------------------------------------------------------------------------
# Single-file HTML (dark terminal theme, Chart.js, auto-refresh 30s)
# ---------------------------------------------------------------------------

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Trading Bot Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  :root {
    --bg: #0d1117; --card: #161b22; --border: #30363d;
    --text: #e6edf3; --muted: #8b949e; --green: #3fb950;
    --red: #f85149; --yellow: #d29922; --blue: #58a6ff;
    --purple: #bc8cff; --orange: #ffa657;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: 'SF Mono', 'Fira Code', monospace; font-size: 13px; }
  header { display: flex; align-items: center; justify-content: space-between; padding: 14px 20px;
           background: var(--card); border-bottom: 1px solid var(--border); }
  header h1 { font-size: 15px; font-weight: 600; letter-spacing: 0.04em; color: var(--blue); }
  .header-right { display: flex; align-items: center; gap: 16px; color: var(--muted); font-size: 11px; }
  .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
  .dot.green { background: var(--green); box-shadow: 0 0 6px var(--green); animation: pulse 2s infinite; }
  .dot.red   { background: var(--red); }
  .dot.grey  { background: var(--muted); }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.4} }

  main { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; padding: 16px; }
  .span2 { grid-column: span 2; }
  .span3 { grid-column: span 3; }

  .card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 14px; }
  .card h2 { font-size: 10px; text-transform: uppercase; letter-spacing: 0.1em; color: var(--muted);
             margin-bottom: 10px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }

  /* Stat tiles */
  .stat-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }
  .stat { background: var(--bg); border: 1px solid var(--border); border-radius: 6px; padding: 12px 10px; text-align: center; }
  .stat .val { font-size: 22px; font-weight: 700; }
  .stat .lbl { font-size: 10px; color: var(--muted); margin-top: 3px; }
  .pos { color: var(--green); }
  .neg { color: var(--red); }
  .neu { color: var(--blue); }

  /* Progress bar */
  .progress-wrap { margin-top: 8px; }
  .progress-label { display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); margin-bottom: 4px; }
  .progress-bar { height: 6px; background: var(--border); border-radius: 3px; overflow: hidden; }
  .progress-fill { height: 100%; border-radius: 3px; transition: width .4s; }
  .fill-green  { background: var(--green); }
  .fill-yellow { background: var(--yellow); }
  .fill-red    { background: var(--red); }

  /* Tables */
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th { color: var(--muted); font-weight: 500; text-align: left; padding: 5px 8px;
       border-bottom: 1px solid var(--border); font-size: 10px; letter-spacing: 0.05em; }
  td { padding: 6px 8px; border-bottom: 1px solid #1c2128; }
  tr:last-child td { border-bottom: none; }
  tr:hover td { background: #1c2128; }

  /* Badges */
  .badge { display: inline-block; padding: 1px 7px; border-radius: 10px; font-size: 10px; font-weight: 600; }
  .badge-green  { background: rgba(63,185,80,.15); color: var(--green); }
  .badge-red    { background: rgba(248,81,73,.15); color: var(--red); }
  .badge-yellow { background: rgba(210,153,34,.15); color: var(--yellow); }
  .badge-blue   { background: rgba(88,166,255,.15); color: var(--blue); }
  .badge-grey   { background: rgba(139,148,158,.15); color: var(--muted); }

  /* Chart */
  .chart-wrap { position: relative; height: 180px; }

  /* Market briefing */
  .brief-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .brief-item { background: var(--bg); border: 1px solid var(--border); border-radius: 6px; padding: 10px; }
  .brief-item .key { font-size: 10px; color: var(--muted); margin-bottom: 4px; }
  .brief-item .bval { font-size: 14px; font-weight: 600; }

  /* Sector pills */
  .pill-row { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 6px; }
  .pill { padding: 2px 8px; border-radius: 10px; font-size: 11px; font-weight: 500; }
  .pill-up { background: rgba(63,185,80,.15); color: var(--green); }
  .pill-dn { background: rgba(248,81,73,.15); color: var(--red); }
  .pill-flat { background: rgba(139,148,158,.12); color: var(--muted); }

  /* Kill criteria */
  .kill-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }

  /* Signal weights */
  .sig-row { display: flex; justify-content: space-between; align-items: center;
             padding: 4px 0; border-bottom: 1px solid #1c2128; }
  .sig-row:last-child { border-bottom: none; }
  .sig-bar-wrap { width: 80px; height: 5px; background: var(--border); border-radius: 3px; overflow: hidden; }
  .sig-bar-fill { height: 100%; border-radius: 3px; }

  /* Refresh ticker */
  .refresh-ring { width: 22px; height: 22px; border-radius: 50%;
                  border: 2px solid var(--border); border-top-color: var(--blue);
                  animation: spin 30s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }

  .empty { color: var(--muted); font-size: 12px; text-align: center; padding: 20px; }

  /* Open positions mini-cards */
  .pos-card { background: var(--bg); border: 1px solid var(--border); border-radius: 6px; padding: 10px; margin-bottom: 6px; }
  .pos-card:last-child { margin-bottom: 0; }
  .pos-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
  .pos-sym { font-size: 14px; font-weight: 700; color: var(--text); }
  .pos-meta { display: flex; gap: 10px; font-size: 11px; color: var(--muted); }
  .pos-prices { display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; font-size: 11px; }
  .pos-prices .pk { color: var(--muted); }
  .pos-prices .pv { font-weight: 600; }
</style>
</head>
<body>

<header>
  <h1>&#x25A3; TRADING BOT &mdash; LIVE MONITOR</h1>
  <div class="header-right">
    <span id="bot-dot"><span class="dot grey"></span> Connecting…</span>
    <span id="day-type" style="color:var(--orange)">—</span>
    <span id="last-cycle" style="color:var(--muted)">—</span>
    <div class="refresh-ring" id="refresh-ring" title="Auto-refresh every 30s"></div>
  </div>
</header>

<main>

  <!-- Today's P&L summary -->
  <div class="card span3" id="card-today">
    <h2>Today — <span id="today-date">—</span></h2>
    <div class="stat-grid">
      <div class="stat">
        <div class="val" id="today-pnl">₹—</div>
        <div class="lbl">Realized P&L</div>
      </div>
      <div class="stat">
        <div class="val" id="today-unreal">₹—</div>
        <div class="lbl">Unrealized P&L</div>
      </div>
      <div class="stat">
        <div class="val neu" id="today-trades">—</div>
        <div class="lbl">Trades Today</div>
      </div>
      <div class="stat">
        <div class="val" id="today-halted">ACTIVE</div>
        <div class="lbl">Session Status</div>
      </div>
    </div>
    <div class="progress-wrap" style="margin-top:12px">
      <div class="progress-label">
        <span>Daily Loss Used</span>
        <span id="dlim-label">0% of ₹30,000</span>
      </div>
      <div class="progress-bar"><div class="progress-fill fill-green" id="dlim-bar" style="width:0%"></div></div>
    </div>
  </div>

  <!-- Open positions -->
  <div class="card span2" id="card-positions">
    <h2>Open Positions</h2>
    <div id="positions-body"><div class="empty">No open positions</div></div>
  </div>

  <!-- Kill Criteria -->
  <div class="card" id="card-kill">
    <h2>Kill Criteria Progress</h2>
    <div id="kill-body"></div>
  </div>

  <!-- Market Briefing -->
  <div class="card span2" id="card-brief">
    <h2>Market Briefing</h2>
    <div id="brief-body"></div>
  </div>

  <!-- Signal Weights -->
  <div class="card" id="card-signals">
    <h2>Signal Weights</h2>
    <div id="signals-body"></div>
  </div>

  <!-- Daily P&L Chart -->
  <div class="card span3">
    <h2>Daily P&L History (₹)</h2>
    <div class="chart-wrap"><canvas id="pnl-chart"></canvas></div>
  </div>

  <!-- Recent Trades -->
  <div class="card span3">
    <h2>Recent Closed Trades</h2>
    <table>
      <thead>
        <tr>
          <th>#</th><th>Time</th><th>Symbol</th><th>Strategy</th>
          <th>Qty</th><th>Entry</th><th>Exit</th><th>Conf</th>
          <th>P&L</th><th>R-Mult</th><th>Exit Reason</th>
        </tr>
      </thead>
      <tbody id="trades-body"></tbody>
    </table>
  </div>

</main>

<script>
let pnlChart = null;

// ── Formatters ──────────────────────────────────────────────────────────────
const fmt  = v => v == null ? "—" : (v >= 0 ? "+" : "") + v.toFixed(2);
const fmtR = v => v == null ? "—" : (v >= 0 ? "+" : "") + v.toFixed(2) + "R";
const fmtP = v => v == null ? "—" : "₹" + Math.abs(v).toFixed(0);
const pnlClass = v => v == null ? "" : v > 0 ? "pos" : v < 0 ? "neg" : "";

function fmtTime(ts) {
  if (!ts) return "—";
  try {
    const d = new Date(ts);
    return d.toLocaleString("en-IN", {timeZone:"Asia/Kolkata", month:"short", day:"2-digit",
      hour:"2-digit", minute:"2-digit", hour12:false});
  } catch { return ts.slice(0,16); }
}

function exitBadge(reason) {
  const map = {
    sl_hit: ["SL Hit","badge-red"], target_hit: ["Target","badge-green"],
    time_stop: ["Time Stop","badge-yellow"], squareoff: ["Squareoff","badge-blue"],
    manual: ["Manual","badge-grey"], unknown: ["—","badge-grey"]
  };
  const [label, cls] = map[reason] || [reason || "—", "badge-grey"];
  return `<span class="badge ${cls}">${label}</span>`;
}

// ── Status ──────────────────────────────────────────────────────────────────
async function loadStatus() {
  const d = await fetch("/api/status").then(r => r.json());
  const alive = d.bot_alive;
  document.getElementById("bot-dot").innerHTML =
    `<span class="dot ${alive ? "green" : "red"}"></span> ${alive ? "LIVE" : "OFFLINE"}`;
  document.getElementById("day-type").textContent =
    (d.day_type || "—").toUpperCase() + " day";
  document.getElementById("last-cycle").textContent = fmtTime(d.last_cycle);
}

// ── Today ────────────────────────────────────────────────────────────────────
async function loadToday() {
  const d = await fetch("/api/today").then(r => r.json());
  const pnl = d.realized_pnl || 0;
  const unreal = d.unrealized_pnl || 0;

  document.getElementById("today-date").textContent =
    new Date().toLocaleDateString("en-IN",{weekday:"long",year:"numeric",month:"long",day:"numeric"});

  const pEl = document.getElementById("today-pnl");
  pEl.textContent = (pnl >= 0 ? "+₹" : "-₹") + Math.abs(pnl).toFixed(0);
  pEl.className = `val ${pnlClass(pnl)}`;

  const uEl = document.getElementById("today-unreal");
  uEl.textContent = (unreal >= 0 ? "+₹" : "-₹") + Math.abs(unreal).toFixed(0);
  uEl.className = `val ${pnlClass(unreal)}`;

  document.getElementById("today-trades").textContent = d.trades_count;

  const hEl = document.getElementById("today-halted");
  hEl.textContent = d.halted ? "HALTED" : "ACTIVE";
  hEl.className = `val ${d.halted ? "neg" : "pos"}`;

  const used = d.daily_used_pct || 0;
  document.getElementById("dlim-bar").style.width = used + "%";
  document.getElementById("dlim-bar").className =
    "progress-fill " + (used < 40 ? "fill-green" : used < 70 ? "fill-yellow" : "fill-red");
  document.getElementById("dlim-label").textContent =
    used.toFixed(1) + "% of ₹" + (d.daily_limit/1000).toFixed(0) + "k";

  // Open positions
  const pb = document.getElementById("positions-body");
  if (!d.open_positions || d.open_positions.length === 0) {
    pb.innerHTML = '<div class="empty">No open positions</div>';
  } else {
    pb.innerHTML = d.open_positions.map(p => `
      <div class="pos-card">
        <div class="pos-top">
          <span class="pos-sym">${p.symbol}</span>
          <span>
            <span class="badge badge-blue">${(p.strategy_type || "mr").toUpperCase()}</span>
            &nbsp;<span class="badge ${p.action==='buy'?'badge-green':'badge-red'}">${p.action.toUpperCase()}</span>
          </span>
        </div>
        <div class="pos-prices">
          <div><div class="pk">Entry</div><div class="pv">₹${(p.entry_price||0).toFixed(2)}</div></div>
          <div><div class="pk">Stop Loss</div><div class="pv neg">₹${(p.current_sl_price||p.stop_loss||0).toFixed(2)}</div></div>
          <div><div class="pk">Target</div><div class="pv pos">₹${(p.target||0).toFixed(2)}</div></div>
          <div><div class="pk">Qty</div><div class="pv">${p.quantity}</div></div>
          <div><div class="pk">Confidence</div><div class="pv">${((p.confidence||0)*100).toFixed(0)}%</div></div>
          <div><div class="pk">ATR</div><div class="pv">₹${(p.atr||0).toFixed(2)}</div></div>
        </div>
      </div>`).join("");
  }
}

// ── Kill Criteria ────────────────────────────────────────────────────────────
async function loadKill() {
  const d = await fetch("/api/killcriteria").then(r => r.json());
  const tradePct = Math.min(d.total / d.target_trades * 100, 100);
  const ePct     = Math.max(0, Math.min(100, (d.expectancy_r + 2) / 4 * 100));
  const eClass   = d.expectancy_r >= 0 ? "pos" : "neg";

  const exitHtml = Object.entries(d.exit_reasons || {}).map(([k,v]) => {
    const cls = k === "target_hit" ? "badge-green" : k === "sl_hit" ? "badge-red" : "badge-grey";
    return `<span class="badge ${cls}" style="margin:2px">${k.replace("_"," ")} ${v}</span>`;
  }).join("");

  document.getElementById("kill-body").innerHTML = `
    <div class="kill-grid">
      <div class="stat">
        <div class="val neu">${d.total}</div>
        <div class="lbl">Trades / ${d.target_trades}</div>
      </div>
      <div class="stat">
        <div class="val ${eClass}">${d.expectancy_r > 0 ? "+" : ""}${d.expectancy_r}R</div>
        <div class="lbl">Expectancy</div>
      </div>
      <div class="stat">
        <div class="val ${d.win_rate >= 40 ? "pos" : "neg"}">${d.win_rate}%</div>
        <div class="lbl">Win Rate</div>
      </div>
      <div class="stat">
        <div class="val ${d.total_pnl >= 0 ? "pos" : "neg"}">${d.total_pnl >= 0 ? "+" : ""}₹${Math.abs(d.total_pnl).toFixed(0)}</div>
        <div class="lbl">Net P&L</div>
      </div>
    </div>
    <div class="progress-wrap" style="margin-top:10px">
      <div class="progress-label">
        <span>Sample Progress</span><span>${d.total} / ${d.target_trades} trades</span>
      </div>
      <div class="progress-bar"><div class="progress-fill fill-blue" style="width:${tradePct}%; background:var(--blue)"></div></div>
    </div>
    <div class="progress-wrap" style="margin-top:6px">
      <div class="progress-label">
        <span>Expectancy vs Target (0R)</span>
        <span class="${eClass}">${d.expectancy_r >= 0 ? "+" : ""}${d.expectancy_r}R</span>
      </div>
      <div class="progress-bar"><div class="progress-fill" style="width:${ePct}%; background:${d.expectancy_r>=0?'var(--green)':'var(--red)'}"></div></div>
    </div>
    <div style="margin-top:10px; font-size:10px; color:var(--muted)">Exit breakdown:</div>
    <div style="margin-top:4px">${exitHtml}</div>
  `;
}

// ── Briefing ─────────────────────────────────────────────────────────────────
async function loadBriefing() {
  const d = await fetch("/api/briefing").then(r => r.json());
  if (!d || !d.date) {
    document.getElementById("brief-body").innerHTML = '<div class="empty">No briefing available</div>';
    return;
  }

  const trendColor = d.nifty_trend === "bullish" ? "var(--green)" :
                     d.nifty_trend === "bearish" ? "var(--red)" : "var(--yellow)";
  const regimeColor = (d.regime?.entry_allowed !== false) ? "var(--green)" : "var(--red)";
  const vixColor = (d.vix?.level || 0) > 20 ? "var(--red)" : (d.vix?.level || 0) > 15 ? "var(--yellow)" : "var(--green)";

  const sectorHtml = Object.entries(d.sector_performance || {}).map(([sec, info]) => {
    const cls = info.change_pct > 0.1 ? "pill-up" : info.change_pct < -0.1 ? "pill-dn" : "pill-flat";
    const sign = info.change_pct >= 0 ? "+" : "";
    return `<span class="pill ${cls}">${sec} ${sign}${info.change_pct.toFixed(2)}%</span>`;
  }).join("");

  document.getElementById("brief-body").innerHTML = `
    <div class="brief-grid">
      <div class="brief-item">
        <div class="key">Nifty Trend</div>
        <div class="bval" style="color:${trendColor}">${(d.nifty_trend||"—").toUpperCase()}</div>
      </div>
      <div class="brief-item">
        <div class="key">VIX ${d.vix?.change_pct != null ? (d.vix.change_pct>=0?"+":"")+d.vix.change_pct.toFixed(1)+"%" : ""}</div>
        <div class="bval" style="color:${vixColor}">${d.vix?.level?.toFixed(2) || "—"} <span style="font-size:11px;color:var(--muted)">${d.vix?.interpretation||""}</span></div>
      </div>
      <div class="brief-item">
        <div class="key">Regime (ADX ${d.regime?.adx?.toFixed(1)||"—"})</div>
        <div class="bval" style="color:${regimeColor}">${(d.regime?.name||"—").toUpperCase()} <span style="font-size:11px;color:var(--muted)">&times;${d.regime?.size_multiplier||1}</span></div>
      </div>
    </div>
    <div style="margin-top:8px; font-size:10px; color:var(--muted)">Sectors</div>
    <div class="pill-row">${sectorHtml}</div>
    <div style="margin-top:8px; font-size:11px; color:var(--muted); line-height:1.5">
      ${d.session_guidance || ""}
    </div>
    <div style="margin-top:6px; font-size:10px; color:var(--border)">Briefing date: ${d.date}</div>
  `;
}

// ── Signal Weights ───────────────────────────────────────────────────────────
async function loadSignals() {
  const d = await fetch("/api/status").then(r => r.json());
  const w = d.signal_weights || {};
  const skip = ["updated","total_trades","baseline_win_rate"];
  const entries = Object.entries(w).filter(([k]) => !skip.includes(k));

  if (!entries.length) {
    document.getElementById("signals-body").innerHTML = '<div class="empty">No weights</div>';
    return;
  }

  // Normalize: baseline 1.0, show deviation
  document.getElementById("signals-body").innerHTML = entries.map(([k, v]) => {
    const dev = v - 1.0;
    const barW = Math.min(100, Math.abs(dev) * 500);
    const barC = dev >= 0 ? "var(--green)" : "var(--red)";
    const sign  = dev >= 0 ? "+" : "";
    return `
      <div class="sig-row">
        <span style="color:var(--muted);font-size:11px">${k.replace(/_/g," ")}</span>
        <div style="display:flex;align-items:center;gap:8px">
          <div class="sig-bar-wrap"><div class="sig-bar-fill" style="width:${barW}%;background:${barC}"></div></div>
          <span style="font-size:11px;color:${barC};width:44px;text-align:right">${v.toFixed(3)}</span>
        </div>
      </div>`;
  }).join("");
}

// ── History Chart ────────────────────────────────────────────────────────────
async function loadChart() {
  const data = await fetch("/api/history").then(r => r.json());
  if (!data.length) return;

  const labels = data.map(d => d.date.slice(5));
  const daily  = data.map(d => d.realized_pnl);
  const cumul  = data.map(d => d.cumulative_pnl);
  const colors = daily.map(v => v >= 0 ? "rgba(63,185,80,0.7)" : "rgba(248,81,73,0.7)");

  const ctx = document.getElementById("pnl-chart").getContext("2d");
  if (pnlChart) pnlChart.destroy();

  pnlChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          type: "bar",
          label: "Daily P&L",
          data: daily,
          backgroundColor: colors,
          borderRadius: 3,
          yAxisID: "y",
        },
        {
          type: "line",
          label: "Cumulative",
          data: cumul,
          borderColor: "rgba(88,166,255,0.9)",
          backgroundColor: "rgba(88,166,255,0.08)",
          borderWidth: 2,
          pointRadius: 3,
          tension: 0.3,
          fill: true,
          yAxisID: "y2",
        }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      animation: { duration: 400 },
      plugins: {
        legend: { labels: { color: "#8b949e", font: { size: 11 } } },
        tooltip: { mode: "index", intersect: false,
          callbacks: { label: ctx => " ₹" + ctx.parsed.y.toFixed(0) }
        }
      },
      scales: {
        x: { ticks: { color: "#8b949e", font: {size:10} }, grid: { color: "#21262d" } },
        y:  { position: "left",  ticks: { color:"#8b949e", font:{size:10},
               callback: v => "₹" + v }, grid: { color:"#21262d" } },
        y2: { position: "right", ticks: { color:"#58a6ff", font:{size:10},
               callback: v => "₹" + v }, grid: { display: false } },
      }
    }
  });
}

// ── Recent Trades ────────────────────────────────────────────────────────────
async function loadTrades() {
  const trades = await fetch("/api/trades").then(r => r.json());
  const tbody = document.getElementById("trades-body");
  if (!trades.length) {
    tbody.innerHTML = '<tr><td colspan="11" class="empty">No closed trades</td></tr>';
    return;
  }

  tbody.innerHTML = trades.map((t, i) => {
    const pnl    = (t.outcome_pnl || 0) + (t.partial_pnl || 0);
    const rClass = t.r_multiple == null ? "" : t.r_multiple > 0 ? "pos" : "neg";
    const strat  = (t.strategy_type || "mr").toUpperCase();
    return `
      <tr>
        <td style="color:var(--muted)">${t.id}</td>
        <td style="color:var(--muted)">${fmtTime(t.timestamp)}</td>
        <td style="font-weight:600">${t.symbol}</td>
        <td><span class="badge badge-blue">${strat}</span></td>
        <td>${t.quantity}</td>
        <td>₹${(t.entry_price||0).toFixed(2)}</td>
        <td>₹${(t.exit_price||0).toFixed(2)}</td>
        <td style="color:var(--muted)">${((t.confidence||0)*100).toFixed(0)}%</td>
        <td class="${pnlClass(pnl)}">${pnl >= 0 ? "+₹" : "-₹"}${Math.abs(pnl).toFixed(0)}</td>
        <td class="${rClass}">${fmtR(t.r_multiple)}</td>
        <td>${exitBadge(t.exit_reason)}</td>
      </tr>`;
  }).join("");
}

// ── Refresh loop ─────────────────────────────────────────────────────────────
async function refresh() {
  await Promise.all([
    loadStatus(),
    loadToday(),
    loadKill(),
    loadBriefing(),
    loadSignals(),
    loadChart(),
    loadTrades(),
  ]);
}

refresh();
setInterval(refresh, 30000);

// Reset CSS spin animation every 30s to keep it in sync
setInterval(() => {
  const el = document.getElementById("refresh-ring");
  el.style.animation = "none";
  el.offsetHeight; // reflow
  el.style.animation = "";
}, 30000);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    print("Dashboard → http://localhost:5050")
    app.run(host="0.0.0.0", port=5050, debug=False, use_reloader=False)
