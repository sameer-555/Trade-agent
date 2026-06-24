"""
config.py — Constants, universe, and agent-adjustable parameters.
All risk limits are derived at runtime from the live Kite portfolio value.
"""

from typing import TypedDict

# ---------------------------------------------------------------------------
# Paper trading mode
# Set DRY_RUN = True to simulate trades without placing real orders.
# All read operations (quotes, positions, portfolio) still use live Kite data.
# Only write operations (place_order, place_sl_order, cancel_order) are simulated.
# Journal, risk_manager, and learning all work normally with fake order IDs.
# ---------------------------------------------------------------------------
DRY_RUN: bool = True   # ← flip to False when ready to go live

# ---------------------------------------------------------------------------
# Capital baseline
# ---------------------------------------------------------------------------
INITIAL_CAPITAL: float = 100_000.0   # fallback only — live value comes from Kite margins
DRY_RUN_CAPITAL: float = 300_000.0   # paper trading capital used when DRY_RUN = True

# ---------------------------------------------------------------------------
# Percentage-based limits (applied against CURRENT_CAPITAL at runtime)
# ---------------------------------------------------------------------------
DAILY_LOSS_LIMIT_PCT: float = 0.10        # 10 % of capital
MAX_POSITION_SIZE_PCT: float = 0.25       # 25 % of capital per trade
PER_TRADE_STOP_LOSS_PCT: float = 0.02     # 2 % per-trade SL

# Weekly drawdown circuit breaker — multi-day survival hygiene.
# Even if daily limits never breach, a slow bleed of 3% × 5 days = 15% can wipe
# out a month of gains. Pause for WEEKLY_DRAWDOWN_PAUSE_DAYS if 5-day rolling
# loss exceeds WEEKLY_DRAWDOWN_LIMIT_PCT of capital.
WEEKLY_DRAWDOWN_LIMIT_PCT: float = 0.15   # 15% over 5 trading days
WEEKLY_DRAWDOWN_LOOKBACK: int = 5
WEEKLY_DRAWDOWN_PAUSE_DAYS: int = 7

MAX_OPEN_POSITIONS: int = 4
MAX_POSITIONS_PER_SECTOR: int = 2   # tightened 2026-06-10 — was 5, no real correlation control
                                    # 5 PSU banks in a banking sell-off = one giant correlated trade

# ---------------------------------------------------------------------------
# Market data
# ---------------------------------------------------------------------------
CANDLE_INTERVAL: str = "5m"
LOOKBACK_DAYS: int = 10   # 10 days of 5m candles ≈ 1050 bars (yfinance cap: 60d for 5m)

MIN_ENTRY_CONFIDENCE: float = 0.55        # below this Claude's BUY is ignored
MIN_ENTRY_SCORE: int = 8                  # scan candidates below this score never reach Claude
HIGH_CONFIDENCE_OVERRIDE_THRESHOLD: float = 0.85  # confidence required to open a 5th/6th position beyond max_open_positions
MAX_ENTRIES_PER_SYMBOL_PER_DAY: int = 2  # allow re-entry on same symbol only once (2 total entries)

# ---------------------------------------------------------------------------
# Mean-reversion blacklist — stocks that historically do NOT bounce reliably.
# Two sources of evidence:
#   [D] Daily 1yr backtest  (569 setups, 101 symbols) — June 2025–June 2026
#   [I] Intraday 5m backtest (5729 setups, 97 symbols) — March–June 2026, 60 days
# Criterion for [D]: ≥3 setups AND (win rate < 35% OR avg < -1.0%)
# Criterion for [I]: ≥40 setups AND win rate < 32% (statistically significant)
# ---------------------------------------------------------------------------
MEAN_REVERSION_BLACKLIST: set = {
    # [D] Daily losers — trend strongly, don't mean-revert
    "BPCL",      # D: 4 setups, 0% win, -3.97% avg
    "POLYCAB",   # D: 3 setups, 0% win, -2.62% avg
    "ITC",       # D: 7 setups, 28.6% win, -2.03% avg — dividend stock, trends down slowly
    "SBICARD",   # D: 7 setups, 14.3% win, -0.80% avg
    "ADANIENT",  # D: 12 setups, 25.0% win, -1.29% avg — momentum name
    "COFORGE",   # D: 12 setups, 25.0% win, -1.17% avg — IT mid-cap, trending
    "INDIGO",    # D: 11 setups, 36.4% win, -2.10% avg — macro-driven, no mean reversion

    # [I] Intraday losers — bounce takes >1 day to materialise (multi-day play only)
    "HDFCBANK",    # I: 74 setups, 20.3% win, -0.37% avg — highly efficient, no intraday edge
    "GAIL",        # I: 39 setups, 20.5% win, -0.40% avg
    "BAJFINANCE",  # I: 70 setups, 25.7% win, -0.49% avg (daily 83% — multi-day play only)
    "VOLTAS",      # I: 92 setups, 26.1% win, -0.39% avg
    "ULTRACEMCO",  # I: 67 setups, 26.9% win, -0.42% avg
    "INDUSINDBK",  # I: 63 setups, 27.0% win, -0.37% avg
    "AMBUJACEM",   # I: 58 setups, 29.3% win, -0.44% avg
    "SHRIRAMFIN",  # I: 69 setups, 30.4% win, -0.56% avg (daily 80% — multi-day play only)
    "M&M",         # I: 58 setups, 31.0% win, -0.41% avg
    "HINDALCO",    # I: 42 setups, 31.0% win, -0.55% avg
}

# ---------------------------------------------------------------------------
# Market hours (IST strings, 24-h HH:MM)
# ---------------------------------------------------------------------------
MARKET_OPEN: str = "09:15"
MARKET_CLOSE: str = "15:15"
SQUAREOFF_TIME: str = "15:00"

# ---------------------------------------------------------------------------
# Entry-window blackouts — refuse new entries in low-edge windows.
# Existing trades and exits are NOT affected; only new entries blocked.
#
# Data: cleaned journal as of 2026-06-10:
#   11:15-12:14 IST → 17 trades, 18% WR, -₹61/trade  ← worst window
#   12:45-13:14    → 9 trades, 56% WR but high variance
#   Thursday afternoons → F&O expiry gamma rebalancing whipsaws mean reversion
# ---------------------------------------------------------------------------
LUNCH_BLACKOUT_START: str = "11:30"   # IST — no new entries until LUNCH_BLACKOUT_END
LUNCH_BLACKOUT_END:   str = "12:45"

# Thursday-only extended blackout (after this time, no new entries).
# NSE Nifty/BankNifty weekly contracts expire Thursday 15:30 IST;
# pinning + gamma rebalancing make intraday mean reversion unreliable post-noon.
THURSDAY_EXPIRY_CUTOFF: str = "12:30"

# Hard VIX veto on new entries.
# Audit (2026-06-10): previous threshold of 25 was too lax — high-VIX sessions
# tend to gap through SLs and invalidate bounce theses faster than mean reversion
# can capture. 22 catches the danger zone before chaos sets in.
VIX_ENTRY_BLOCK_LEVEL: float = 22.0

# Calendar-based event blackouts — JSON file checked each cycle.
# When today matches a blackout entry: full_day blocks all entries,
# afternoon blocks entries after EVENT_AFTERNOON_CUTOFF.
EVENT_CALENDAR_FILE: str = "event_calendar.json"
EVENT_AFTERNOON_CUTOFF: str = "12:00"   # IST

# ---------------------------------------------------------------------------
# DRY_RUN slippage — keep paper P&L honest by mimicking real-market fill cost.
# Calibrated against Zerodha NSE intraday observations on ₹50k-class orders:
#   BUY  fills ~3-5 bps above LTP (cross the ask)
#   SELL fills ~3-5 bps below LTP (cross the bid)
#   SL-M sell can be 5-10 bps worse than trigger on a gap
# Without this, DRY_RUN P&L overstates live readiness by ~₹40-80 per round trip.
# ---------------------------------------------------------------------------
DRY_RUN_SLIPPAGE_BPS: float = 5.0       # market orders — 0.05% adverse
DRY_RUN_SLM_SLIPPAGE_BPS: float = 8.0   # stop-loss triggers — worse, gap-driven

# ---------------------------------------------------------------------------
# Agent-adjustable parameters (Claude may override within bounds below)
# These are the *current session* values. The morning reset restores them to
# DEFAULT_RISK_PARAMS, then re-applies any explicit owner overrides from
# runtime_overrides.json (set via Telegram) — Claude's in-session changes
# never survive past one trading day.
# ---------------------------------------------------------------------------
DEFAULT_RISK_PARAMS: dict = {
    "daily_loss_limit_pct": 0.10,
    "position_size_pct": 0.25,
    "per_trade_stop_loss_pct": 0.02,
    "max_open_positions": 4,
}
AGENT_RISK_PARAMS: dict = dict(DEFAULT_RISK_PARAMS)

# Emergency stop placed on recovered/orphaned positions when the original
# ATR-based SL is unknown. This is a PRICE distance below LTP/avg price —
# distinct from per_trade_stop_loss_pct, which is capital-at-risk sizing.
EMERGENCY_SL_PRICE_PCT: float = 0.02

# ---------------------------------------------------------------------------
# Hard limits — Claude CANNOT exceed these under any circumstances
# ---------------------------------------------------------------------------
HARD_LIMITS: dict = {
    "daily_loss_limit_pct_max": 0.15,
    "position_size_pct_max": 0.35,
    "max_open_positions_max": 6,
    # Minimum values (Claude may tighten freely)
    "daily_loss_limit_pct_min": 0.05,
    "position_size_pct_min": 0.10,
    "per_trade_stop_loss_pct_min": 0.01,
    "per_trade_stop_loss_pct_max": 0.04,
    "max_open_positions_min": 2,
}

# ---------------------------------------------------------------------------
# ORB (Opening Range Breakout) strategy parameters
# ---------------------------------------------------------------------------
ORB_RANGE_MINUTES: int = 30             # opening range window (9:15–9:44 IST)
ORB_MIN_RANGE_WIDTH_PCT: float = 0.30   # skip if range < 0.3% of price (choppy open)
ORB_MIN_VOLUME_RATIO: float = 1.5       # breakout candle must have ≥ 1.5× avg volume
ORB_MAX_RSI: float = 70.0              # don't chase if RSI already > 70
ORB_ENTRY_CUTOFF_HOUR: int = 12        # no new ORB entries after noon
ORB_BLACKLIST: set = set()             # populated after backtesting; empty = all universe eligible

# ---------------------------------------------------------------------------
# Day classification — determines which strategy runs each session
# ---------------------------------------------------------------------------
DAY_TYPE_GAP_TREND_PTS: float = 70.0   # overnight Nifty gap > 70pts → trend signal
DAY_TYPE_VIX_TREND: float = 18.0       # VIX > 18 → trend signal
DAY_TYPE_ADX_TREND: float = 30.0       # ADX > 30 at open → trend signal

# ---------------------------------------------------------------------------
# Reward-to-risk model — REBUILT 2026-06-17 from live MFE/MAE data (n=8 clean).
#
# What the excursion data showed: every winner reached ~+1.0 to +1.4R and then
# REVERSED; the two-phase "book half at +1R, run the rest to 2.5R" exit gave the
# runner straight back through the breakeven stop (avg winner ended ~+0.5R or
# less, e.g. TATACOMM peaked +1.4R and finished -0.09R). Mean-reversion bounces
# pop and fade — they do not trend to 2.5R. So: TAKE THE BOUNCE.
#
# New exit: FULL position out at a fixed +1.2R target, hard -1R ATR stop, and a
# trailing stop that activates at +1R as a backstop if the target isn't reached.
# No partial, no breakeven-scratch. Two clean outcomes: +1.2R win or -1R loss.
# ---------------------------------------------------------------------------
TARGET_RR: float = 1.0                  # MR hard target = entry + 1.0 × SL distance (full exit).
                                        # All 8 sampled winners peaked ≥+1.0R, so booking AT +1.0R
                                        # captures every one. Take the bounce; don't wait for more
                                        # (the data shows they fade). Hard -1R ATR stop on the loss
                                        # side; the trail is just a backstop if a cycle misses the
                                        # exact target touch.
ENABLE_PARTIAL_BOOKING: bool = False    # was the source of the runner-scratch leak — OFF
PARTIAL_PROFIT_RR: float = 1.0          # (unused while ENABLE_PARTIAL_BOOKING is False)
MIN_SL_DISTANCE_PCT: float = 0.004      # 0.3% → 0.4%: tighter stops make the trade so small
                                        # that round-trip charges eat the whole edge

# ---------------------------------------------------------------------------
# Tier-based position sizing (data-driven, intraday-corrected)
#
# Original 3-day backtest suggested Tier 1 (RSI<25) was strongest. But the live
# intraday journal (n=26 with RSI signals as of 2026-06-10) showed the OPPOSITE:
#
#   Tier 1 RSI<25   : 7 trades, 29% WR, -₹247/trade  ← falling-knife zone
#   Tier 2 RSI 25-30: 12 trades, 42% WR, +₹8/trade   ← only profitable band
#   Tier 3 RSI 30-33: 7 trades, 29% WR, -₹90/trade   ← marginal
#
# Reason: 3-day backtest exits give time for bounces; intraday catches the
# capitulation phase BEFORE the reversal. Extreme oversold = knife-catching.
#
# These multipliers stack with regime_mult; HARD_LIMITS clamps at 35%.
# Sample sizes are small — revisit after 100+ trades per tier.
# ---------------------------------------------------------------------------
TIER_SIZE_MULT_T1: float = 0.75   # RSI < 25  — DOWNSIZE: live capitulation risk
TIER_SIZE_MULT_T2: float = 1.25   # RSI 25-30 — UPSIZE: only profitable band
TIER_SIZE_MULT_T3: float = 0.50   # RSI 30-33 — DOWNSIZE: marginal in both samples

# Trailing stop loss
TRAILING_SL_PCT: float = 0.015           # ORB trail: 1.5% below current price
TRAILING_SL_ATR_MULT: float = 1.0        # MR trail: 1.0× ATR (was 0.5 — too tight, knocked out winners)
TRAILING_SL_ACTIVATION_RR: float = 1.0   # activate trail only at +1R (was +0.5% absolute)

# ---------------------------------------------------------------------------
# SWING TRADING (2026-06-18 pivot) — the only strategy that backtested net-
# profitable after costs (backtest_swing.py: +0.05R net over 5yr, 1645 setups).
# Same oversold signal (BB-lower + RSI≤33 + volume) but on DAILY candles, held
# in DELIVERY (CNC) for up to MAX_HOLD days, with a persistent GTT stop/target.
# ---------------------------------------------------------------------------
SWING_MODE: bool = True                   # master switch: run swing, not intraday
SWING_CANDLE_INTERVAL: str = "1d"
SWING_LOOKBACK_DAYS: int = 150            # ~100 trading days — enough for BB(20)/RSI(14) on daily
SWING_STOP_PCT: float = 0.05             # 5% stop below entry (the value validated in the backtest)
SWING_TARGET_RR: float = 2.0             # exit target at +2R (sweep: 2-3R best net)
SWING_MAX_HOLD_DAYS: int = 10            # force-exit after this many trading days
SWING_MAX_POSITIONS: int = 5             # delivery is full cash (no leverage) → cap concurrent holds
SWING_RISK_PCT: float = 0.01            # risk 1% of capital per trade (→ ~20% position at 5% stop)
SWING_SCAN_HOUR: int = 15                # run the once-daily scan at 15:20 IST (near close)
SWING_SCAN_MINUTE: int = 20

# ---------------------------------------------------------------------------
# Kite MCP endpoint
# ---------------------------------------------------------------------------
KITE_MCP_URL: str = "https://mcp.kite.trade/mcp"

# ---------------------------------------------------------------------------
# Stock universe — NSE large-cap / Nifty 50 components
# ---------------------------------------------------------------------------
STOCK_UNIVERSE: list[str] = [
    # Nifty 50 — highest liquidity, tightest spreads, cleanest intraday signals
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
    "HINDUNILVR", "SBIN", "BHARTIARTL", "KOTAKBANK", "LT",
    "AXISBANK", "ASIANPAINT", "MARUTI", "TITAN", "SUNPHARMA",
    "WIPRO", "ULTRACEMCO", "NESTLEIND", "POWERGRID", "NTPC",
    "TECHM", "HCLTECH", "BAJFINANCE", "BAJAJFINSV", "TATAPOWER",
    "TATASTEEL", "JSWSTEEL", "HINDALCO", "ONGC", "COALINDIA",
    "BPCL", "GRASIM", "DIVISLAB", "DRREDDY", "CIPLA",
    "EICHERMOT", "HEROMOTOCO", "BRITANNIA", "TATACONSUM", "ADANIENT",
    "ADANIPORTS", "INDUSINDBK", "TRENT", "ITC", "BAJAJ-AUTO", "M&M",
    "SHRIRAMFIN",
    # Nifty Next 50 / large-cap — liquid F&O names only
    "IRCTC", "HAL", "BEL", "DLF", "APOLLOHOSP",
    "TVSMOTOR", "NAUKRI", "PERSISTENT", "COFORGE", "GAIL",
    # Banking & Finance — PSU and private banks, NBFCs, insurance
    "BANKBARODA", "CANBK", "PNB", "UNIONBANK", "FEDERALBNK",
    "IDFCFIRSTB", "BANDHANBNK", "AUBANK",
    "CHOLAFIN", "MUTHOOTFIN", "MANAPPURAM", "LICHSGFIN",
    "PFC", "RECLTD", "SBICARD", "HDFCAMC",
    "HDFCLIFE", "ICICIPRULI", "SBILIFE", "ICICIGI", "LICI",
    # IT — mid-large cap software
    "MPHASIS", "OFSS", "TATATECH", "KPITTECH",
    # Industrials & Capital Goods
    "ABB", "BHEL", "CGPOWER", "HAVELLS", "POLYCAB", "SIEMENS",
    "CUMMINSIND", "ASTRAL", "TIINDIA",
    # Pharma & Healthcare
    "LUPIN", "AUROPHARMA", "TORNTPHARM", "ZYDUSLIFE",
    "GLENMARK", "BIOCON", "ALKEM", "MAXHEALTH",
    # Energy & Metals
    "IOC", "NMDC", "SAIL", "VEDL",
    # FMCG & Consumer
    "GODREJCP", "MARICO",
    # Cement
    "AMBUJACEM", "SHREECEM",
    # Chemicals
    "PIDILITIND",
    # Auto components & OEM
    "BOSCHLTD", "MOTHERSON",
    # Realty & Infrastructure
    "OBEROIRLTY", "PRESTIGE",
    # Telecom, Aviation, Consumer Durables
    "INDUSTOWER", "INDIGO", "DIXON", "VOLTAS", "TATACOMM",
    # Logistics
    "CONCOR",
    # Jewellery
    "KALYANKJIL",
    # Fintech & new-age
    "POLICYBZR",
]

# ---------------------------------------------------------------------------
# Claude model IDs
# ---------------------------------------------------------------------------
CLAUDE_ROUTINE_MODEL: str = "claude-sonnet-4-6"  # Telegram agent, learning, hold/exit
CLAUDE_ENTRY_MODEL: str = "claude-sonnet-4-6"   # new trade entry decisions

# ---------------------------------------------------------------------------
# Claude API cost tracking — the bot must out-earn its own brain.
# USD per million tokens (input, output); verified against Anthropic pricing
# 2026-06-12. Unknown models fall back to the Sonnet rate.
# ---------------------------------------------------------------------------
CLAUDE_PRICING_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-opus-4-8": (5.00, 25.00),
}
CLAUDE_PRICING_DEFAULT: tuple[float, float] = (3.00, 15.00)
USD_INR_RATE: float = 88.0   # update occasionally; precision doesn't matter much here

# ---------------------------------------------------------------------------
# Kill criteria — the pre-committed go/no-go decision rule.
# Clean data starts 2026-06-12: honest SL simulation (gap fills + slippage +
# intra-cycle dips) and the risk-cap fix both landed that day; trades before
# then are not comparable. The daily summary tracks progress toward this.
# ---------------------------------------------------------------------------
KILL_CRITERIA: dict = {
    "clean_data_start": "2026-06-12",   # count trades from this date only
    "min_trades": 150,                  # decision point: n trades...
    "min_expectancy_r": 0.0,            # ...if expectancy still below this → stop/redesign
}

# ---------------------------------------------------------------------------
# Daily profit target — stop new entries once hit, protect the gain
# ---------------------------------------------------------------------------
DAILY_PROFIT_TARGET_PCT: float = 0.03    # 3% of capital — gives full trading day before locking in

# ---------------------------------------------------------------------------
# Mechanical exit rules (replace Claude hold/exit loop)
# ---------------------------------------------------------------------------
TIME_STOP_MINUTES: int = 60              # exit if flat after this many minutes
TIME_STOP_FLAT_THRESHOLD: float = 0.003  # "flat" = P&L within ±0.3% of entry
SECTOR_COLLAPSE_PCT: float = 0.025       # sector down >2.5% today AND trade underwater → exit

# ---------------------------------------------------------------------------
# Sector map — used for the diversification gate (MAX_POSITIONS_PER_SECTOR)
# and sector-collapse mechanical exit detection
# ---------------------------------------------------------------------------
SECTOR_MAP: dict[str, str] = {
    # Finance / NBFC
    "BAJFINANCE": "Finance",  "BAJAJFINSV": "Finance",  "CHOLAFIN": "Finance",
    "MUTHOOTFIN": "Finance",  "LICHSGFIN": "Finance",   "ABCAPITAL": "Finance",
    "SBICARD": "Finance",     "RECLTD": "Finance",      "PFC": "Finance",
    "HDFCAMC": "Finance",     "MANAPPURAM": "Finance",
    # Insurance
    "SBILIFE": "Insurance",   "ICICIPRULI": "Insurance", "LICI": "Insurance",
    "HDFCLIFE": "Insurance",  "ICICIGI": "Insurance",
    # Banking
    "HDFCBANK": "Banking",    "ICICIBANK": "Banking",   "KOTAKBANK": "Banking",
    "SBIN": "Banking",        "AXISBANK": "Banking",    "INDUSINDBK": "Banking",
    "BANKBARODA": "Banking",  "CANBK": "Banking",       "FEDERALBNK": "Banking",
    "IDFCFIRSTB": "Banking",  "BANDHANBNK": "Banking",  "PNB": "Banking",
    "UNIONBANK": "Banking",   "AUBANK": "Banking",
    # IT
    "TCS": "IT",       "INFY": "IT",    "WIPRO": "IT",      "HCLTECH": "IT",
    "TECHM": "IT",     "MPHASIS": "IT", "PERSISTENT": "IT", "COFORGE": "IT",
    "OFSS": "IT",      "NAUKRI": "IT",  "TATATECH": "IT",   "KPITTECH": "IT",
    # Energy & Oil
    "RELIANCE": "Energy",  "ONGC": "Energy",  "BPCL": "Energy",    "IOC": "Energy",
    "COALINDIA": "Energy", "TATAPOWER": "Energy", "NTPC": "Energy", "POWERGRID": "Energy",
    "GAIL": "Energy",      "SOLARINDS": "Energy", "POWERINDIA": "Energy",
    # Metal & Mining
    "TATASTEEL": "Metal",  "JSWSTEEL": "Metal",  "HINDALCO": "Metal",
    "VEDL": "Metal",       "SAIL": "Metal",       "NMDC": "Metal",
    # Auto & Auto Components
    "MARUTI": "Auto",    "EICHERMOT": "Auto",   "HEROMOTOCO": "Auto",  "M&M": "Auto",
    "TVSMOTOR": "Auto",  "BOSCHLTD": "Auto",    "BAJAJ-AUTO": "Auto",
    "MOTHERSON": "Auto", "TIINDIA": "Auto",      "SCHAEFFLER": "Auto",
    # Pharma
    "SUNPHARMA": "Pharma",  "DRREDDY": "Pharma",   "CIPLA": "Pharma",
    "DIVISLAB": "Pharma",   "LUPIN": "Pharma",     "AUROPHARMA": "Pharma",
    "TORNTPHARM": "Pharma", "ZYDUSLIFE": "Pharma", "GLENMARK": "Pharma",
    "BIOCON": "Pharma",     "ALKEM": "Pharma",     "LAURUSLABS": "Pharma",
    # FMCG & Consumer Staples
    "HINDUNILVR": "FMCG",  "ITC": "FMCG",     "NESTLEIND": "FMCG",
    "BRITANNIA": "FMCG",   "TATACONSUM": "FMCG", "GODREJCP": "FMCG",
    "COLPAL": "FMCG",      "MARICO": "FMCG",
    # Retail & Consumer Discretionary
    "TRENT": "Retail",   "DMART": "Retail",  "NYKAA": "Retail",
    "JUBLFOOD": "Retail", "PAGEIND": "Retail",
    # Cement
    "ULTRACEMCO": "Cement",  "SHREECEM": "Cement",  "AMBUJACEM": "Cement",
    # Industrial & Capital Goods
    "LT": "Infrastructure",  "SIEMENS": "Industrial",  "ABB": "Industrial",
    "BHEL": "Industrial",    "CGPOWER": "Industrial",  "HAVELLS": "Industrial",
    "POLYCAB": "Industrial", "CUMMINSIND": "Industrial", "ASTRAL": "Industrial",
    # Telecom
    "BHARTIARTL": "Telecom",  "INDUSTOWER": "Telecom",  "TATACOMM": "Telecom",
    # Aviation
    "INDIGO": "Aviation",
    # Chemicals
    "PIDILITIND": "Chemicals",  "UPL": "Chemicals",  "DEEPAKNTR": "Chemicals",
    "PIIND": "Chemicals",
    # Consumer Durables
    "VOLTAS": "ConsumerDurables",  "DIXON": "ConsumerDurables",  "MRF": "Auto",
    # Realty
    "DLF": "Realty",  "OBEROIRLTY": "Realty",  "PRESTIGE": "Realty",  "GODREJPROP": "Realty",
    # Other
    "ASIANPAINT": "Paints",   "APOLLOHOSP": "Healthcare",  "MAXHEALTH": "Healthcare",
    "HAL": "Defence",         "BEL": "Defence",
    "ADANIENT": "Conglomerate", "ADANIPORTS": "Ports",   "CONCOR": "Logistics",
    "TITAN": "Jewellery",     "KALYANKJIL": "Jewellery",  "GRASIM": "Diversified",
    "IRCTC": "Travel",        "PAYTM": "Fintech",       "POLICYBZR": "Fintech",
    "SHRIRAMFIN": "Finance",
    "TATACHEM": "Chemicals",
}

# Maps our SECTOR_MAP names → get_sector_performance() keys (for collapse detection)
# Sectors not listed here have no sector-perf equivalent — collapse rule won't fire for them
SECTOR_TO_PERF_KEY: dict[str, str] = {
    "Banking": "Banking",   "Finance": "Banking",   "Insurance": "Banking",
    "IT": "IT",             "Energy": "Energy",     "Metal": "Metal",
    "Auto": "Auto",         "Pharma": "Pharma",     "FMCG": "FMCG",
    "Realty": "Realty",
}

# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
LOG_FILE: str = "trading_agent.log"
DB_FILE: str = "journal.db"
ALERTS_CONFIG_FILE: str = "alerts_config.json"
BOT_STATE_FILE: str = "bot_state.json"
