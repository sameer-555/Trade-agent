"""
kite_client.py — Persistent-session MCP client for the Kite Connect MCP server.

Key design: one MCP session is opened at startup and reused for ALL tool calls.
Kite MCP authentication is session-scoped — opening a new session after login
loses the auth state. A dedicated background event loop keeps the async session
alive across synchronous caller threads.

Retry logic: 3 attempts with exponential back-off (1s → 2s → 4s).
On session error the session is reset and reopened automatically.
Raises KiteConnectionError after all retries are exhausted.
"""

import asyncio
import csv
from datetime import timedelta
import io
import json
import logging
import re
import threading
import time
from datetime import datetime, timedelta
from typing import Any, Optional

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

import config

logger = logging.getLogger(__name__)


class KiteConnectionError(Exception):
    """Raised when Kite MCP is unreachable after all retries."""


class KiteClient:
    """
    Wraps the Kite MCP server via a single persistent MCP session.

    A background thread runs its own asyncio event loop.
    All public (synchronous) methods submit coroutines to that loop
    via run_coroutine_threadsafe(), so the session stays alive between calls.
    """

    def __init__(self, mcp_url: str = config.KITE_MCP_URL) -> None:
        self._url = mcp_url

        # Background event loop + thread
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

        # Persistent session state (None until _open_session_async succeeds)
        self._session: Optional[ClientSession] = None
        self._http_ctx = None   # streamablehttp_client context manager
        self._sess_ctx = None   # ClientSession context manager

        # symbol → instrument_token cache (populated by load_instruments)
        self._instrument_token_cache: dict[str, int] = {
            "^NSEI": 256265,   # Nifty 50 index — hardcoded, never changes
        }

    # ------------------------------------------------------------------
    # Internal async core
    # ------------------------------------------------------------------

    def _run(self, coro, timeout: int = 60) -> Any:
        """Submit a coroutine to the background loop and block until done."""
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=timeout)

    def _reset_event_loop(self) -> None:
        """
        Replace the background event loop entirely.

        Dropping session references without __aexit__ leaves stale anyio task
        groups running in the old loop. A fresh loop wipes all of that state so
        the next _open_session_async starts completely clean.
        """
        self._session = None
        self._http_ctx = None
        self._sess_ctx = None
        old_loop = self._loop
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        old_loop.call_soon_threadsafe(old_loop.stop)
        logger.debug("MCP event loop reset — fresh loop started")

    async def _open_session_async(self) -> None:
        """Open the persistent MCP session (no-op if already open)."""
        if self._session is not None:
            return
        http_ctx = streamablehttp_client(
            self._url,
            timeout=timedelta(seconds=60),
            sse_read_timeout=timedelta(seconds=300),
        )
        read, write, _ = await http_ctx.__aenter__()
        sess_ctx = ClientSession(read, write)
        session = await sess_ctx.__aenter__()
        await session.initialize()
        self._http_ctx = http_ctx
        self._sess_ctx = sess_ctx
        self._session = session
        logger.debug("Persistent MCP session opened")

    async def _close_session_async(self) -> None:
        """Discard session references (loop reset handles anyio cleanup)."""
        self._session = None
        self._http_ctx = None
        self._sess_ctx = None

    async def _call_async(self, tool_name: str, tool_input: dict) -> Any:
        """Call one MCP tool on the persistent session."""
        await self._open_session_async()
        result = await self._session.call_tool(tool_name, tool_input)
        for block in result.content:
            if hasattr(block, "text"):
                try:
                    return json.loads(block.text)
                except (json.JSONDecodeError, TypeError):
                    return block.text
        return {}

    @staticmethod
    def _unwrap_exc(exc: Exception) -> Exception:
        """Extract the real exception from an anyio BaseExceptionGroup wrapper."""
        if hasattr(exc, "exceptions") and exc.exceptions:
            return exc.exceptions[0]
        return exc

    def _call(self, tool_name: str, tool_input: dict) -> Any:
        """
        Synchronous wrapper with retry logic.
        Resets the event loop only on non-transient errors.
        """
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                return self._run(self._call_async(tool_name, tool_input))
            except Exception as exc:
                exc = self._unwrap_exc(exc)
                err_msg = str(exc).lower()
                # Tool doesn't exist on this MCP server — no retry, no reset
                if "not found" in err_msg:
                    raise KiteConnectionError(
                        f"Kite MCP tool '{tool_name}' not found: {exc}"
                    ) from exc
                last_exc = exc
                is_transient = any(code in err_msg for code in ("429", "524", "502", "503", "timeout", "timed out"))
                wait = 5 * (attempt + 1) if is_transient else 2 ** attempt
                if is_transient:
                    logger.warning(
                        "Kite MCP '%s' attempt %d/3 — transient error (%s), retrying in %ds (session kept)",
                        tool_name, attempt + 1, exc, wait,
                    )
                else:
                    logger.warning(
                        "Kite MCP '%s' attempt %d/3 failed: %s — resetting event loop, retrying in %ds",
                        tool_name, attempt + 1, exc, wait,
                    )
                    self._reset_event_loop()
                time.sleep(wait)

        raise KiteConnectionError(
            f"Kite MCP tool '{tool_name}' failed after 3 attempts: {last_exc}"
        )

    # ------------------------------------------------------------------
    # Tool discovery
    # ------------------------------------------------------------------

    async def _list_tools_async(self) -> list[str]:
        await self._open_session_async()
        result = await self._session.list_tools()
        return [t.name for t in result.tools]

    def list_available_tools(self) -> list[str]:
        """Return names of all tools exposed by the connected MCP server."""
        try:
            tools = self._run(self._list_tools_async())
            logger.info("Kite MCP available tools: %s", tools)
            return tools
        except Exception as exc:
            logger.warning("Could not list MCP tools: %s", exc)
            return []

    # ------------------------------------------------------------------
    # Authentication
    # ------------------------------------------------------------------

    def is_authenticated(self) -> bool:
        """Check if the current session is authenticated via get_profile."""
        try:
            result = self._call("get_profile", {})
            if isinstance(result, str) and "log in" in result.lower():
                return False
            return bool(result)
        except Exception as exc:
            logger.debug("is_authenticated check failed (%s) — assuming not authenticated",
                         self._unwrap_exc(exc))
            return False

    async def _login_flow_async(self, timeout_seconds: int = 600) -> bool:
        """
        Perform the full OAuth flow on the PERSISTENT session.

        1. Open (or reuse) the session
        2. Call 'login' → display URL
        3. Poll 'get_profile' on the SAME session every 5 s
        4. Return True once Kite confirms authentication
        """
        await self._open_session_async()

        # Get login URL
        login_result = await self._session.call_tool("login", {})
        login_msg = ""
        for block in login_result.content:
            if hasattr(block, "text"):
                login_msg = block.text
                break

        url_match = re.search(
            r"https://kite\.zerodha\.com/connect/login\S+", login_msg
        )
        login_url = url_match.group(0).rstrip(")") if url_match else login_msg

        print(f"\n{'='*60}")
        print("KITE LOGIN REQUIRED")
        print("Open this URL in your browser:\n")
        print(f"  {login_url}\n")
        print(f"Waiting up to {timeout_seconds}s for you to log in...")
        print("=" * 60)
        logger.info("Kite OAuth URL: %s", login_url)

        # Send login URL to Telegram directly (bypass queue — alert thread may not be running yet)
        try:
            import alerts as _alerts
            msg = f"🔑 <b>Kite Login Required</b>\n\nTap to log in:\n{login_url}"
            for recipient in _alerts._load_recipients():
                _alerts._send_to_recipient(recipient, msg)
        except Exception as exc:
            logger.warning("Could not send login URL to Telegram: %s", exc)

        # Poll on the same open session
        poll_interval = 5
        for _ in range(timeout_seconds // poll_interval):
            await asyncio.sleep(poll_interval)
            try:
                profile_result = await self._session.call_tool("get_profile", {})
                for block in profile_result.content:
                    if hasattr(block, "text"):
                        text = block.text
                        if "log in" not in text.lower():
                            try:
                                data = json.loads(text)
                                if isinstance(data, dict) and (
                                    data.get("user_id") or data.get("user_name")
                                ):
                                    logger.info(
                                        "Kite authenticated as: %s (%s)",
                                        data.get("user_name"),
                                        data.get("user_id"),
                                    )
                                    return True
                            except (json.JSONDecodeError, TypeError):
                                pass
                        break
            except Exception as exc:
                logger.debug("Auth poll error (non-fatal): %s", exc)

        logger.error("Kite login timed out after %ds", timeout_seconds)
        return False

    def login_and_wait(self, timeout_seconds: int = 600) -> bool:
        """
        Blocking OAuth login — keeps the persistent session open until done.
        Resets the event loop before each attempt so stale anyio state is gone.
        Returns True on success, False on timeout or error.
        """
        self._reset_event_loop()
        try:
            return self._run(self._login_flow_async(timeout_seconds), timeout=timeout_seconds + 10)
        except Exception as exc:
            inner = self._unwrap_exc(exc)
            logger.error("login_and_wait failed: %s", inner)
            return False

    # ------------------------------------------------------------------
    # Response coercion helpers
    # ------------------------------------------------------------------

    def _as_dict(self, result: Any, tool: str) -> dict:
        if isinstance(result, dict):
            return result
        logger.warning("Kite '%s' returned %s (expected dict): %s",
                       tool, type(result).__name__, str(result)[:200])
        return {}

    def _as_list(self, result: Any, key: str, tool: str) -> list[dict]:
        if isinstance(result, list):
            return result
        if isinstance(result, dict):
            return result.get(key, [])
        logger.warning("Kite '%s' returned %s (expected list): %s",
                       tool, type(result).__name__, str(result)[:200])
        return []

    # ------------------------------------------------------------------
    # Instruments & historical data
    # ------------------------------------------------------------------

    _TOKEN_CACHE_FILE = "instrument_token_cache.json"

    def _save_token_cache(self) -> None:
        """Persist the token cache to disk with today's date so it survives restarts."""
        try:
            data = {
                "date": datetime.now().strftime("%Y-%m-%d"),
                "tokens": {k: v for k, v in self._instrument_token_cache.items()
                           if k != "^NSEI"},  # ^NSEI is hardcoded, no need to persist
            }
            with open(self._TOKEN_CACHE_FILE, "w") as f:
                json.dump(data, f)
        except Exception as exc:
            logger.warning("Could not save token cache: %s", exc)

    def _load_token_cache(self) -> bool:
        """
        Load token cache from disk if it was saved today.
        Returns True if cache was loaded successfully, False if stale or missing.
        """
        try:
            with open(self._TOKEN_CACHE_FILE) as f:
                data = json.load(f)
            if data.get("date") != datetime.now().strftime("%Y-%m-%d"):
                return False
            tokens = data.get("tokens", {})
            if not tokens:
                return False
            self._instrument_token_cache.update({k: int(v) for k, v in tokens.items()})
            logger.info("Instrument token cache loaded from disk (%d tokens)", len(tokens))
            return True
        except (FileNotFoundError, KeyError, ValueError):
            return False
        except Exception as exc:
            logger.warning("Could not load token cache: %s", exc)
            return False

    def load_instruments(self, exchange: str = "NSE", cache_only: bool = False) -> None:
        """
        Fetch instrument tokens and build the symbol → token cache.
        Loads from disk cache if already fetched today (avoids 50 API calls on restart).
        Primary: get_instruments (bulk fetch for whole exchange).
        Fallback: search_instruments per symbol (when bulk tool is unavailable).

        cache_only=True: only attempt disk cache, skip network fetch if stale.
        Use this at startup outside market hours; pass False for the 9:10am morning reset.
        """
        if self._load_token_cache():
            return  # already have today's tokens
        if cache_only:
            logger.info("Instrument token cache is stale — will refresh at morning reset (9:10am IST)")
            return

        try:
            result = self._call("get_instruments", {"exchange": exchange})
            instruments = self._parse_instruments(result)
            loaded = 0
            for inst in instruments:
                sym = inst.get("tradingsymbol", "")
                token = inst.get("instrument_token")
                if sym and token:
                    try:
                        self._instrument_token_cache[sym] = int(token)
                        loaded += 1
                    except (ValueError, TypeError):
                        pass
            logger.info("Instruments loaded: %d %s tokens cached", loaded, exchange)
            self._save_token_cache()
        except KiteConnectionError as exc:
            if "not found" in str(exc).lower():
                logger.info("get_instruments unavailable — falling back to search_instruments per symbol")
                try:
                    import market_scanner
                    preload_syms = market_scanner.get_active_universe()
                except Exception:
                    preload_syms = config.STOCK_UNIVERSE
                self._load_instruments_via_search(preload_syms)
            else:
                logger.warning("load_instruments failed (%s): %s", exchange, exc)
        except Exception as exc:
            logger.warning(
                "load_instruments failed (%s) — historical data will fall back to yfinance: %s",
                exchange, exc,
            )

    def _load_instruments_via_search(self, symbols: list) -> None:
        """
        Call search_instruments for each symbol to populate the token cache.
        Only caches the exact NSE match — partial matches are discarded.
        """
        loaded = 0
        for symbol in symbols:
            time.sleep(0.4)  # stay under Kite MCP rate limit (~3 req/s)
            try:
                result = self._call("search_instruments", {"query": symbol})
                instruments = result if isinstance(result, list) else []
                for inst in instruments:
                    ts = inst.get("tradingsymbol", "")
                    exch = inst.get("exchange", "")
                    token = inst.get("instrument_token")
                    if ts == symbol and exch == "NSE" and token:
                        try:
                            self._instrument_token_cache[symbol] = int(token)
                            loaded += 1
                        except (ValueError, TypeError):
                            pass
                        break
            except Exception as exc:
                logger.debug("search_instruments failed for %s: %s", symbol, exc)
        logger.info("search_instruments: %d/%d symbols resolved to Kite tokens",
                    loaded, len(symbols))
        self._save_token_cache()

    def _parse_instruments(self, result: Any) -> list[dict]:
        """Handle both CSV-string and list-of-dict responses from get_instruments."""
        if isinstance(result, list):
            return [r if isinstance(r, dict) else {} for r in result]
        if isinstance(result, str) and result.strip():
            try:
                reader = csv.DictReader(io.StringIO(result))
                return list(reader)
            except Exception:
                pass
        return []

    def get_historical_data(
        self,
        symbol: str,
        interval: str = "5minute",
        days: int = 10,
    ) -> Optional[list]:
        """
        Fetch OHLCV candles from Kite for *symbol*.

        Returns a list of [datetime, open, high, low, close, volume] lists,
        or None if the symbol has no cached token or the call fails.

        Kite intervals: minute | 3minute | 5minute | 10minute | 15minute |
                        30minute | 60minute | day | week | month
        """
        token = self._instrument_token_cache.get(symbol)
        if not token:
            logger.info("No instrument token for %s — falling back to yfinance", symbol)
            return None

        now = datetime.now()
        from_dt = (now - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
        to_dt = now.strftime("%Y-%m-%d %H:%M:%S")

        try:
            result = self._call("get_historical_data", {
                "instrument_token": token,
                "interval": interval,
                "from_date": from_dt,
                "to_date": to_dt,
            })
            # Kite MCP may return {"candles": [...]} or {"data": {"candles": [...]}} or a bare list
            if isinstance(result, dict):
                candles = (
                    result.get("candles")
                    or result.get("data", {}).get("candles")
                    or []
                )
            elif isinstance(result, list):
                candles = result
            else:
                candles = []

            if candles:
                logger.debug("Kite: %d candles fetched for %s", len(candles), symbol)
            return candles if candles else None
        except Exception as exc:
            logger.warning("Kite get_historical_data failed for %s: %s", symbol, exc)
            return None

    # ------------------------------------------------------------------
    # Portfolio & account
    # ------------------------------------------------------------------

    def get_portfolio(self) -> dict:
        result = self._call("get_positions", {})
        if isinstance(result, list):
            return {"net": result, "day": []}
        if isinstance(result, dict):
            return result
        # Kite returned a string or None — treat as a connection problem so
        # the cycle's KiteConnectionError handler can fall back to journal data.
        raise KiteConnectionError(
            f"get_positions returned unexpected type {type(result).__name__}: {str(result)[:200]}"
        )

    def get_margins(self) -> dict:
        return self._as_dict(self._call("get_margins", {"segment": "equity"}), "get_margins")

    def get_quote(self, symbol: str, exchange: str = "NSE") -> dict:
        return self._as_dict(
            self._call("get_quotes", {"instruments": [f"{exchange}:{symbol}"]}), "get_quotes"
        )

    def get_quotes(self, symbols: list[str], exchange: str = "NSE") -> dict[str, float]:
        """Batch-fetch LTPs for multiple symbols in a single MCP call."""
        if not symbols:
            return {}
        instruments = [f"{exchange}:{s}" for s in symbols]
        try:
            # Use get_ltp — lightweight endpoint that returns only last traded price.
            result = self._call("get_ltp", {"instruments": instruments})
            if not isinstance(result, dict):
                result = {}
            out = {}
            for s in symbols:
                val = result.get(f"{exchange}:{s}")
                if isinstance(val, dict):
                    price = float(val.get("last_price", 0) or 0)
                elif isinstance(val, (int, float)):
                    price = float(val)
                else:
                    price = 0.0
                if price > 0:
                    out[s] = price
            return out
        except Exception as exc:
            logger.warning("get_quotes batch failed (%d symbols): %s", len(symbols), exc)
            return {}

    def get_orders(self) -> list[dict]:
        return self._as_list(self._call("get_orders", {}), "orders", "get_orders")

    def get_order_status(self, order_id: str) -> dict:
        result = self._call("get_order_history", {"order_id": order_id})
        # Kite returns a list of state transitions — last entry is most recent
        if isinstance(result, list) and result:
            return dict(result[-1])
        return self._as_dict(result, "get_order_history")

    # ------------------------------------------------------------------
    # Order placement
    # ------------------------------------------------------------------

    def place_order(
        self,
        symbol: str,
        exchange: str,
        action: str,
        quantity: int,
        order_type: str,
        price: Optional[float],
        trade_type: str = "intraday",
    ) -> str:
        if config.DRY_RUN:
            import time as _time
            fake_id = f"DRYRUN_{action.upper()}_{symbol}_{int(_time.time())}"
            logger.info(
                "[DRY RUN] Would place %s %s x%d %s @ %s — fake order_id=%s",
                action.upper(), symbol, quantity, order_type,
                f"₹{price:.2f}" if price else "MARKET", fake_id,
            )
            return fake_id

        product = "MIS" if trade_type == "intraday" else "CNC"
        tool_input: dict[str, Any] = {
            "tradingsymbol": symbol,
            "exchange": exchange,
            "transaction_type": action.upper(),
            "quantity": quantity,
            "order_type": order_type.upper(),
            "product": product,
            "variety": "regular",
        }
        if order_type.upper() == "LIMIT" and price is not None:
            tool_input["price"] = price

        result = self._call("place_order", tool_input)
        order_id = str(
            result.get("order_id") or result.get("data", {}).get("order_id", "")
        ) if isinstance(result, dict) else ""
        if not order_id:
            raise KiteConnectionError(f"place_order returned no order_id: {result}")
        logger.info("Placed %s order %s x%d — order_id=%s", action, symbol, quantity, order_id)
        return order_id

    def place_sl_order(
        self,
        symbol: str,
        exchange: str,
        action: str,
        quantity: int,
        trigger_price: float,
        trade_type: str = "intraday",
    ) -> str:
        if config.DRY_RUN:
            import time as _time
            fake_id = f"DRYRUN_SLM_{symbol}_{int(_time.time())}"
            logger.info(
                "[DRY RUN] Would place SL-M %s x%d trigger=₹%.2f — fake sl_order_id=%s",
                symbol, quantity, trigger_price, fake_id,
            )
            return fake_id

        product = "MIS" if trade_type == "intraday" else "CNC"
        tool_input: dict[str, Any] = {
            "tradingsymbol": symbol,
            "exchange": exchange,
            "transaction_type": action.upper(),
            "quantity": quantity,
            "order_type": "SL-M",
            "product": product,
            "trigger_price": trigger_price,
            "variety": "regular",
        }
        result = self._call("place_order", tool_input)
        order_id = str(
            result.get("order_id") or result.get("data", {}).get("order_id", "")
        ) if isinstance(result, dict) else ""
        if not order_id:
            raise KiteConnectionError(f"place_sl_order returned no order_id: {result}")
        logger.info("Placed SL-M order %s x%d trigger=%.2f — sl_order_id=%s",
                    symbol, quantity, trigger_price, order_id)
        return order_id

    def cancel_order(self, order_id: str, variety: str = "regular") -> None:
        if config.DRY_RUN:
            logger.info("[DRY RUN] Would cancel order %s", order_id)
            return
        self._call("cancel_order", {"order_id": order_id, "variety": variety})
        logger.info("Cancelled order %s", order_id)

    # ------------------------------------------------------------------
    # GTT (Good-Till-Triggered) — persistent exchange-side exits for SWING.
    #
    # An intraday SL-M order is cancelled by the exchange at end of day. A swing
    # position is held for days, so its stop/target must live on the exchange
    # independently of whether this bot is running. A GTT does exactly that:
    # it sits for up to a year and fires an order when price hits a trigger.
    #
    # For a long swing exit we use a TWO-LEG OCO (one-cancels-other) GTT:
    #   leg 1 (stop):   SELL when price falls to stop_trigger
    #   leg 2 (target): SELL when price rises to target_trigger
    # Whichever fires first cancels the other. Set once at entry, then forget.
    #
    # NOTE: Kite GTT places LIMIT orders (not MARKET). The stop leg's limit is
    # set a touch BELOW its trigger so it still fills if price ticks through.
    # ------------------------------------------------------------------

    def place_gtt_oco(
        self,
        symbol: str,
        exchange: str,
        quantity: int,
        last_price: float,
        stop_trigger: float,
        target_trigger: float,
        action: str = "SELL",
        limit_buffer_pct: float = 0.003,
    ) -> str:
        """
        Place a two-leg OCO GTT (stop + target) for a delivery (CNC) swing exit.
        Returns the GTT trigger id (string).
        """
        if config.DRY_RUN:
            fake_id = f"DRYRUN_GTT_{symbol}_{int(time.time())}"
            logger.info(
                "[DRY RUN] Would place OCO GTT %s x%d stop=₹%.2f target=₹%.2f (ltp=₹%.2f) — %s",
                symbol, quantity, stop_trigger, target_trigger, last_price, fake_id,
            )
            return fake_id

        def _leg(trigger: float, is_stop: bool) -> dict:
            # Stop leg: limit slightly below trigger so it fills through a gap.
            # Target leg: limit at the trigger (we're happy to sell at target).
            limit = trigger * (1 - limit_buffer_pct) if is_stop else trigger
            return {
                "transaction_type": action.upper(),
                "quantity": quantity,
                "order_type": "LIMIT",
                "product": "CNC",
                "price": round(limit, 2),
            }

        tool_input: dict[str, Any] = {
            "trigger_type": "two-leg",
            "tradingsymbol": symbol,
            "exchange": exchange,
            "trigger_values": [round(stop_trigger, 2), round(target_trigger, 2)],
            "last_price": round(last_price, 2),
            "orders": [_leg(stop_trigger, True), _leg(target_trigger, False)],
        }
        result = self._call("place_gtt_order", tool_input)
        gtt_id = str(
            result.get("trigger_id") or result.get("id")
            or result.get("data", {}).get("trigger_id", "")
        ) if isinstance(result, dict) else ""
        if not gtt_id:
            raise KiteConnectionError(f"place_gtt_oco returned no trigger_id: {result}")
        logger.info("Placed OCO GTT %s x%d stop=%.2f target=%.2f — gtt_id=%s",
                    symbol, quantity, stop_trigger, target_trigger, gtt_id)
        return gtt_id

    def modify_gtt_oco(
        self,
        gtt_id: str,
        symbol: str,
        exchange: str,
        quantity: int,
        last_price: float,
        stop_trigger: float,
        target_trigger: float,
        action: str = "SELL",
        limit_buffer_pct: float = 0.003,
    ) -> str:
        """Modify an existing OCO GTT — used to trail the stop up as price rises."""
        if config.DRY_RUN:
            logger.info("[DRY RUN] Would modify GTT %s — stop=₹%.2f target=₹%.2f",
                        gtt_id, stop_trigger, target_trigger)
            return gtt_id

        def _leg(trigger: float, is_stop: bool) -> dict:
            limit = trigger * (1 - limit_buffer_pct) if is_stop else trigger
            return {
                "transaction_type": action.upper(),
                "quantity": quantity,
                "order_type": "LIMIT",
                "product": "CNC",
                "price": round(limit, 2),
            }

        tool_input: dict[str, Any] = {
            "trigger_id": gtt_id,
            "trigger_type": "two-leg",
            "tradingsymbol": symbol,
            "exchange": exchange,
            "trigger_values": [round(stop_trigger, 2), round(target_trigger, 2)],
            "last_price": round(last_price, 2),
            "orders": [_leg(stop_trigger, True), _leg(target_trigger, False)],
        }
        self._call("modify_gtt_order", tool_input)
        logger.info("Modified GTT %s — stop=%.2f target=%.2f", gtt_id, stop_trigger, target_trigger)
        return gtt_id

    def delete_gtt(self, gtt_id: str) -> None:
        if config.DRY_RUN:
            logger.info("[DRY RUN] Would delete GTT %s", gtt_id)
            return
        self._call("delete_gtt_order", {"trigger_id": gtt_id})
        logger.info("Deleted GTT %s", gtt_id)

    def get_gtts(self) -> list[dict]:
        """List active GTT triggers — used on restart to reconcile swing exits."""
        return self._as_list(self._call("get_gtts", {}), "triggers", "get_gtts")
