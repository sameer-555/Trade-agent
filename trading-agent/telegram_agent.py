"""
telegram_agent.py — Agentic Claude assistant for the trading bot owner.

Only the owner (owner_chat_id in alerts_config.json) can use this.
All other recipients receive standard alerts only — no chat capability.

Features:
  - Multi-turn conversation: last 20 messages per chat persisted to chat_history.json
  - Claude tool-use: read_file, query_db, update_param, write_file
  - All parameter changes written to runtime_overrides.json (survive restarts)
"""

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

from anthropic import Anthropic

import config

logger = logging.getLogger(__name__)
_anthropic = Anthropic()

CHAT_HISTORY_FILE = "chat_history.json"
RUNTIME_OVERRIDES_FILE = "runtime_overrides.json"
MAX_HISTORY_MESSAGES = 20   # 20 messages ≈ 10 user/assistant turns
BOT_DIR = Path(__file__).parent

READABLE_FILES = {
    "strategy_notes.json", "alerts_config.json", "bot_state.json",
    "config.py", "agent.py", "journal.py", "risk_manager.py",
    "market_data.py", "learning.py", "alerts.py", "main.py",
    "telegram_agent.py", "runtime_overrides.json", "chat_history.json",
    "trading_agent.log",
}

WRITABLE_JSON_FILES = {"runtime_overrides.json", "alerts_config.json"}

SYSTEM_PROMPT = """\
You are an expert assistant for an NSE intraday trading bot (Zerodha Kite).
You help the owner monitor, manage, and adjust the bot in real time via Telegram.

Strategy: MEAN REVERSION — buying oversold Nifty 50 stocks when they hit the Bollinger lower band.
Mode: DRY RUN (paper trading). Market: NSE intraday, 9:15am–3pm IST.

You have tools to access the bot's internals:
  read_file  — read logs, config files, strategy notes, Python source
  query_db   — run SELECT queries on journal.db to inspect trades
  update_param — change a live bot parameter (persisted to runtime_overrides.json)
  write_file — write JSON config files

Always use tools to fetch current data before answering questions about trades, P&L, or settings.
Never guess numbers — fetch them.

journal.db schema (trades table):
  id, symbol, action, quantity, entry_price, exit_price, stop_loss, current_sl_price,
  outcome_pnl, status (open/closed), timestamp, exit_timestamp, trade_type, exchange,
  kite_order_id, kite_sl_order_id, confidence, reasoning, self_correction_notes, partial_booked

Adjustable parameters:
  max_open_positions       int   2–6
  position_size_pct        float 0.10–0.35
  daily_loss_limit_pct     float 0.05–0.15
  per_trade_stop_loss_pct  float 0.01–0.04
  min_entry_confidence     float 0.40–0.80
  paused                   bool

Keep replies concise. Use plain text (no HTML). Format money as ₹X,XXX.XX.
"""

TOOLS = [
    {
        "name": "read_file",
        "description": (
            "Read a file from the trading bot directory. "
            "Use for logs, config, strategy notes, and source code. "
            f"Readable files: {sorted(READABLE_FILES)}"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "Filename only (no directory path). E.g. 'trading_agent.log'",
                }
            },
            "required": ["filename"],
        },
    },
    {
        "name": "query_db",
        "description": (
            "Run a SELECT query on journal.db. Returns up to 50 rows as JSON. "
            "Use this to check today's trades, P&L, open positions, etc."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sql": {
                    "type": "string",
                    "description": "SQL SELECT statement. Only SELECT is allowed.",
                }
            },
            "required": ["sql"],
        },
    },
    {
        "name": "update_param",
        "description": (
            "Update a live bot parameter. Takes effect immediately and is saved to "
            "runtime_overrides.json so it persists across restarts."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "string",
                    "description": (
                        "Parameter name: max_open_positions, position_size_pct, "
                        "daily_loss_limit_pct, per_trade_stop_loss_pct, "
                        "min_entry_confidence, paused"
                    ),
                },
                "value": {
                    "description": "New value. Use int for max_open_positions, float for percentages, bool for paused.",
                },
            },
            "required": ["param", "value"],
        },
    },
    {
        "name": "write_file",
        "description": f"Write a JSON config file. Only allowed for: {sorted(WRITABLE_JSON_FILES)}",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string"},
                "content": {"type": "string", "description": "Valid JSON string to write"},
            },
            "required": ["filename", "content"],
        },
    },
]


# ---------------------------------------------------------------------------
# Conversation history
# ---------------------------------------------------------------------------

def _trim_history(messages: list) -> list:
    """
    Trim to MAX_HISTORY_MESSAGES then repair orphaned tool-call boundaries.

    Two cases the API rejects:
      A) History STARTS with a user turn that has tool_result blocks but the
         preceding assistant turn (with the matching tool_use) was cut off.
         Fix: strip from the front until the first message is a plain user turn.

      B) History ENDS with an assistant turn that has tool_use blocks but no
         following user turn with the matching tool_result (e.g. a crash mid-turn
         or a trimming boundary landed inside a pair).
         Fix: strip from the end until the last message is not an unpaired tool_use.
    """
    trimmed = messages[-MAX_HISTORY_MESSAGES:]

    # Fix A — strip orphaned tool_result from the front
    while trimmed:
        first = trimmed[0]
        if first.get("role") == "user":
            content = first.get("content", "")
            if isinstance(content, str):
                break
            if isinstance(content, list) and not any(
                isinstance(b, dict) and b.get("type") == "tool_result"
                for b in content
            ):
                break
        trimmed = trimmed[1:]

    # Fix B — remove trailing assistant turn if it ends with an unpaired tool_use
    # (last message is tool_use with no following tool_result because the turn was
    # interrupted before the result could be appended)
    while trimmed:
        last = trimmed[-1]
        if last.get("role") != "assistant":
            break
        content = last.get("content", [])
        if not isinstance(content, list) or not any(
            isinstance(b, dict) and b.get("type") == "tool_use"
            for b in content
        ):
            break  # last assistant turn has no tool_use — clean
        trimmed = trimmed[:-1]  # orphaned tool_use — strip it

    return trimmed


def _load_history() -> dict:
    path = BOT_DIR / CHAT_HISTORY_FILE
    if not path.exists():
        return {}
    try:
        with path.open() as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.error("chat history load failed: %s", exc)
        return {}


def _save_history(history: dict) -> None:
    try:
        with open(BOT_DIR / CHAT_HISTORY_FILE, "w") as fh:
            json.dump(history, fh, indent=2, default=str)
    except Exception as exc:
        logger.error("chat history save failed: %s", exc)


def _serialize_content(content: Any) -> Any:
    """Convert Anthropic SDK content blocks to plain JSON-serializable dicts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        result = []
        for block in content:
            if hasattr(block, "model_dump"):
                d = block.model_dump()
            elif isinstance(block, dict):
                d = block
            else:
                d = vars(block)
            # Strip SDK-internal fields not accepted by the API
            d.pop("caller", None)
            result.append(d)
        return result
    return content


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def _tool_read_file(filename: str) -> str:
    if "/" in filename or "\\" in filename or ".." in filename:
        return "Error: filename must not contain path separators."
    if filename not in READABLE_FILES:
        return f"Error: '{filename}' is not readable. Allowed: {sorted(READABLE_FILES)}"
    path = BOT_DIR / filename
    if not path.exists():
        return f"Error: '{filename}' does not exist."
    try:
        content = path.read_text(encoding="utf-8")
        if len(content) > 8000:
            content = "[...truncated — showing last 8000 chars...]\n" + content[-8000:]
        return content
    except Exception as exc:
        return f"Error reading file: {exc}"


def _tool_query_db(sql: str) -> str:
    if not sql.strip().upper().startswith("SELECT"):
        return "Error: only SELECT queries are allowed."
    try:
        conn = sqlite3.connect(str(BOT_DIR / config.DB_FILE))
        conn.row_factory = sqlite3.Row
        rows = conn.execute(sql).fetchmany(50)
        conn.close()
        if not rows:
            return "No rows returned."
        return json.dumps([dict(r) for r in rows], indent=2, default=str)
    except Exception as exc:
        return f"DB error: {exc}"


def _tool_update_param(param: str, value: Any) -> str:
    _RISK_KEYS = {
        "max_open_positions", "position_size_pct",
        "daily_loss_limit_pct", "per_trade_stop_loss_pct",
    }
    try:
        if param in _RISK_KEYS:
            limits = config.HARD_LIMITS
            pmin = limits.get(f"{param}_min")
            pmax = limits.get(f"{param}_max")
            v = int(value) if param == "max_open_positions" else float(value)
            if pmin is not None and v < pmin:
                return f"Error: {param} minimum is {pmin}"
            if pmax is not None and v > pmax:
                return f"Error: {param} maximum is {pmax}"
            config.AGENT_RISK_PARAMS[param] = v
            saved_val = v
        elif param == "min_entry_confidence":
            v = float(value)
            if not (0.40 <= v <= 0.80):
                return "Error: min_entry_confidence must be between 0.40 and 0.80"
            config.MIN_ENTRY_CONFIDENCE = v
            saved_val = v
        elif param == "paused":
            import alerts as _al
            v = bool(value)
            _al.set_paused(v)
            saved_val = v
        else:
            return (
                f"Error: unknown param '{param}'. "
                f"Supported: {sorted(_RISK_KEYS | {'min_entry_confidence', 'paused'})}"
            )

        # Persist to runtime_overrides.json
        overrides_path = BOT_DIR / RUNTIME_OVERRIDES_FILE
        overrides: dict = {}
        if overrides_path.exists():
            try:
                overrides = json.loads(overrides_path.read_text())
            except Exception:
                pass
        overrides[param] = saved_val
        overrides_path.write_text(json.dumps(overrides, indent=2))
        logger.info("Agent updated param: %s = %s", param, saved_val)
        return f"OK: {param} set to {saved_val} (saved to runtime_overrides.json)"

    except Exception as exc:
        return f"Error: {exc}"


def _tool_write_file(filename: str, content: str) -> str:
    if filename not in WRITABLE_JSON_FILES:
        return f"Error: can only write to {sorted(WRITABLE_JSON_FILES)}"
    try:
        json.loads(content)  # validate JSON before writing
    except Exception as exc:
        return f"Error: content is not valid JSON — {exc}"
    try:
        (BOT_DIR / filename).write_text(content, encoding="utf-8")
        return f"Written {len(content)} bytes to {filename}"
    except Exception as exc:
        return f"Error: {exc}"


def _execute_tool(name: str, tool_input: dict) -> str:
    if name == "read_file":
        return _tool_read_file(tool_input.get("filename", ""))
    if name == "query_db":
        return _tool_query_db(tool_input.get("sql", ""))
    if name == "update_param":
        return _tool_update_param(tool_input.get("param", ""), tool_input.get("value"))
    if name == "write_file":
        return _tool_write_file(tool_input.get("filename", ""), tool_input.get("content", ""))
    return f"Unknown tool: {name}"


# ---------------------------------------------------------------------------
# Main agentic loop
# ---------------------------------------------------------------------------

def _process_message(chat_id: str, text: str) -> str:
    """
    Run the agentic Claude loop for one user message.
    Returns the final plain-text reply.
    """
    history = _load_history()
    # Sanitise on load — removes any orphaned tool_result starts from prior trimming
    messages: list[dict] = list(_trim_history(history.get(chat_id, [])))
    messages.append({"role": "user", "content": text})

    final_text = "Sorry, I could not complete that request. Please try again."

    for _ in range(10):  # safety cap: max 10 tool-call rounds per turn
        response = _anthropic.messages.create(
            model=config.CLAUDE_ROUTINE_MODEL,
            max_tokens=2048,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )
        try:
            import journal as _journal
            _journal.log_api_call(config.CLAUDE_ROUTINE_MODEL,
                                  response.usage.input_tokens, response.usage.output_tokens)
        except Exception:
            pass

        # Append assistant response (serialized for JSON storage)
        messages.append({
            "role": "assistant",
            "content": _serialize_content(response.content),
        })

        if response.stop_reason in ("end_turn", "max_tokens"):
            for block in response.content:
                if hasattr(block, "text"):
                    final_text = block.text
                    break
            if response.stop_reason == "max_tokens":
                logger.warning("Telegram agent hit max_tokens — response may be truncated")
            break

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if hasattr(block, "type") and block.type == "tool_use":
                    logger.info("Telegram agent tool: %s %s", block.name, block.input)
                    result = _execute_tool(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })
            messages.append({"role": "user", "content": tool_results})
            continue

        logger.warning("Telegram agent unexpected stop_reason: %s", response.stop_reason)
        break

    # Persist trimmed history — _trim_history ensures no orphaned tool_result at the start
    history[chat_id] = _trim_history(messages)
    _save_history(history)
    return final_text


def handle_message(chat_id: str, text: str) -> None:
    """
    Callback registered with alerts.register_nlp_handler.
    Runs in the alerts command-listener thread — sends reply via Telegram.
    """
    import alerts as _al
    try:
        reply = _process_message(chat_id, text)
        _al._send_reply(chat_id, reply)
    except Exception as exc:
        logger.error("Telegram agent failed for chat_id=%s: %s", chat_id, exc)
        _al._send_reply(chat_id, "⚠️ Agent error — please try again or use /help for fixed commands.")
