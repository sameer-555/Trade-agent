# Autonomous Indian Stock Trading Agent

A Python-based autonomous trading agent for NSE/BSE via Zerodha Kite Connect,
powered by Anthropic Claude for decision-making and Telegram for real-time alerts.

---

## Prerequisites

- Python 3.11+
- A [Zerodha](https://zerodha.com) account with [Kite Connect API](https://kite.trade) subscription
- An [Anthropic API key](https://console.anthropic.com)
- A Telegram account (free)

---

## Installation

```bash
git clone <repo-url>
cd trading-agent
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Configuration

### 1. Environment variables

```bash
cp .env.example .env
# Edit .env and fill in both values:
#   ANTHROPIC_API_KEY=...
#   TELEGRAM_BOT_TOKEN=...
```

### 2. Telegram setup

**a. Create your bot**
1. Open Telegram and search for `@BotFather`
2. Send `/newbot` and follow the prompts
3. Copy the bot token BotFather gives you into `.env` as `TELEGRAM_BOT_TOKEN`

**b. Get your chat ID**
1. Start a conversation with your new bot (send it any message)
2. Open this URL in a browser (replace `YOUR_TOKEN`):
   ```
   https://api.telegram.org/botYOUR_TOKEN/getUpdates
   ```
3. Find `"chat": {"id": 123456789}` in the JSON response — that number is your `chat_id`

**c. Fill `alerts_config.json`**
```json
{
  "recipients": [
    {"name": "Primary", "chat_id": "123456789"},
    {"name": "Backup",  "chat_id": "987654321"}
  ]
}
```

### 3. Kite OAuth (first run)

The bot connects to Kite via the MCP server at `https://mcp.kite.trade/mcp`.
On first run, it will open a browser tab for Zerodha OAuth login.
After authentication, the session token is cached automatically by mcp-remote.

**On a headless server:** complete the OAuth login locally first, then copy the
session token directory (usually `~/.mcp-remote/`) to the server before deploying.

---

## Running

```bash
source venv/bin/activate
python main.py

# Follow logs in another terminal:
tail -f trading_agent.log

# Inspect the trade journal:
sqlite3 journal.db "SELECT * FROM trades ORDER BY id DESC LIMIT 20;"
```

### Safe stop

Press `Ctrl+C` — the bot closes all open intraday positions before exiting.

---

## Deploying to a VPS (Ubuntu + pm2)

```bash
# On the server — install Python 3.11 if needed
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt install python3.11 python3.11-venv -y

# Install pm2
npm install -g pm2

# Clone and set up
git clone <repo-url>
cd trading-agent
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Copy credentials (NOT in git):
#   .env
#   alerts_config.json
#   ~/.mcp-remote/  (Kite OAuth session tokens from local machine)

# Start with pm2
pm2 start main.py --interpreter python3.11 --name trading-bot
pm2 save
pm2 startup
```

---

## Architecture

```
main.py          Scheduler, startup/recovery, orchestration
agent.py         Claude decision engine (sonnet for hold/exit, opus for entries)
market_data.py   yfinance candles + pandas-ta indicators + universe scan
kite_client.py   Direct MCP client (no LLM round-trip) with 3x retry
risk_manager.py  P&L tracking, daily limits, hard-limit enforcement
journal.py       SQLite trade journal
alerts.py        Telegram Bot API notifications
config.py        All constants, stock universe, risk parameters
```

### Agent cycle (every 15 min, 9:15am–3:15pm IST, Mon–Fri)

1. Fetch portfolio state and live capital from Kite
2. Check daily P&L — halt + squareoff if loss limit breached
3. For each open position: re-evaluate indicators, ask Claude (sonnet) hold/exit
4. Scan 50-stock universe for new candidates (RSI, MACD crossover, volume)
5. Ask Claude (opus) for new entry decision on top candidates
6. Execute approved order; immediately place exchange-side SL-M
7. If SL placement fails → CRITICAL Telegram alert + close position immediately
8. Apply Claude's risk param changes (clamped to hard limits)

### Risk controls

| Parameter | Default | Claude range | Hard max |
|---|---|---|---|
| Daily loss limit | 10% | 5–15% | 15% |
| Position size | 25% | 10–35% | 35% |
| Per-trade SL | 2% | 1–4% | 4% |
| Max open positions | 4 | 2–6 | 6 |

All monetary limits computed against the **live** portfolio value from Kite.

---

## Monitoring

- **Logs**: `trading_agent.log` — full DEBUG log with IST timestamps
- **Journal**: `journal.db` — every trade, outcome, and Claude's reasoning
- **Telegram**: real-time alerts for every trade, warnings, and 3:30pm daily summary
- **Console**: INFO-level summary + daily summary printed to stdout

---

## Risk Disclaimer

This software is for educational and research purposes only. Algorithmic trading
involves substantial financial risk. Past performance does not guarantee future
results. You are solely responsible for any trades executed using this software.
Always test with paper trading before using real capital.
