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

MAX_OPEN_POSITIONS: int = 4
MAX_POSITIONS_PER_SECTOR: int = 5   # allow up to 5 concurrent positions in the same sector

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
# Agent-adjustable parameters (Claude may override within bounds below)
# These are the *current session* values; reset to defaults each morning.
# ---------------------------------------------------------------------------
AGENT_RISK_PARAMS: dict = {
    "daily_loss_limit_pct": 0.10,
    "position_size_pct": 0.25,
    "per_trade_stop_loss_pct": 0.02,
    "max_open_positions": 4,
}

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
# Trailing stop loss
# ---------------------------------------------------------------------------
TRAILING_SL_PCT: float = 0.015          # trail SL 1.5% below current price
TRAILING_SL_ACTIVATION_PCT: float = 0.005  # only start trailing once trade is +0.5% up

# Partial profit booking
PARTIAL_PROFIT_RR: float = 1.5          # book 50% when unrealised gain = 1.5× initial risk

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
CLAUDE_ENTRY_MODEL: str = "claude-opus-4-7"     # new trade entry decisions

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
# Sector map — used for diversification gate (max 1 position per sector)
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
