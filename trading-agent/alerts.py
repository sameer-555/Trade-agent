"""
alerts.py — Telegram Bot API alerts.

Severity levels:
  CRITICAL  🚨  — crash, daily loss limit, SL failure, recovery mode
  WARNING   ⚠️  — start failure, yfinance errors, unrealised loss, Claude failure
  INFO      📊  — start summary, trade placed, daily summary

Messages use Telegram HTML parse_mode.
Rate limit: 1 message / minute / recipient.
Never crashes the main loop — all errors are caught and logged.
Retry failed alerts once after 60 seconds via background thread.
"""

import json
import logging
import os
import queue
import re
import smtplib
import threading
import time
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

import requests

import config

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")

TELEGRAM_API = "https://api.telegram.org/bot{token}/sendMessage"
RATE_LIMIT_SECONDS = 60

# ---------------------------------------------------------------------------
# Telegram command state (STOP / PAUSE / RESUME / STATUS)
# ---------------------------------------------------------------------------
_paused: bool = False
_cmd_update_offset: int = 0

# Optional callback registered by main.py for natural-language config commands.
# Signature: (chat_id: str, text: str) -> None
_nlp_command_callback = None


def is_paused() -> bool:
    return _paused


def set_paused(value: bool) -> None:
    global _paused
    _paused = value


def register_nlp_handler(fn) -> None:
    """Register a callback that handles free-text config commands via Claude."""
    global _nlp_command_callback
    _nlp_command_callback = fn

# Per-recipient last-sent timestamp (keyed by chat_id)
_last_sent: dict[str, float] = {}
_rate_lock = threading.Lock()

# Background send queue: items are (recipient_dict, html_message, attempt)
_alert_queue: queue.Queue = queue.Queue()


def _bot_token() -> str:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    if not token:
        logger.warning("TELEGRAM_BOT_TOKEN not set — Telegram alerts disabled")
    return token


def _load_recipients() -> list[dict]:
    """Load recipients from config file. Cached after first successful load."""
    if _recipients_cache:
        return _recipients_cache
    path = Path(config.ALERTS_CONFIG_FILE)
    if not path.exists():
        logger.warning("alerts_config.json not found — Telegram alerts disabled")
        return []
    try:
        with path.open() as fh:
            data = json.load(fh)
        recipients = data.get("recipients", [])
        _recipients_cache.extend(recipients)
        return recipients
    except Exception as exc:
        logger.error("Failed to load alerts_config.json: %s", exc)
        return []


# Populated on first call to _load_recipients()
_recipients_cache: list[dict] = []


def _send_to_recipient(recipient: dict, html_message: str) -> bool:
    """
    Send one Telegram message. Blocks for rate-limit delay if needed.
    Called only from the background sender thread — blocking is safe here.
    """
    token = _bot_token()
    if not token:
        return False

    chat_id = str(recipient.get("chat_id", ""))
    name = recipient.get("name", chat_id)
    if not chat_id:
        logger.warning("Recipient '%s' has no chat_id — skipping", name)
        return False

    # Compute wait under the lock, sleep outside so other recipients aren't blocked.
    # Reserve the slot immediately to prevent a second recipient from underestimating wait.
    # After sleeping, overwrite with the actual send timestamp to prevent drift.
    with _rate_lock:
        last = _last_sent.get(chat_id, 0.0)
        now = time.time()
        wait = max(0.0, RATE_LIMIT_SECONDS - (now - last))
        _last_sent[chat_id] = now + wait  # temporary reservation

    if wait > 0:
        logger.debug("Rate-limit: waiting %.1fs before sending to %s", wait, name)
        time.sleep(wait)
        with _rate_lock:
            _last_sent[chat_id] = time.time()  # correct to actual send time, prevents drift

    # Telegram hard limit is 4096 chars — an over-long message fails with HTTP 400
    # and would be dropped entirely after one retry. Truncate at a line boundary
    # (formatting tags in our messages are mostly line-scoped) instead.
    if len(html_message) > 4000:
        cut = html_message[:4000]
        nl = cut.rfind("\n")
        if nl > 0:
            cut = cut[:nl]
        html_message = cut + "\n…(truncated)"

    url = TELEGRAM_API.format(token=token)
    try:
        resp = requests.post(
            url,
            json={"chat_id": chat_id, "text": html_message, "parse_mode": "HTML"},
            timeout=15,
        )
        if resp.status_code == 200 and resp.json().get("ok"):
            logger.info("Telegram alert sent to %s", name)
            return True
        # Malformed HTML (e.g. a tag unbalanced by truncation) → resend as plain
        # text rather than losing the alert entirely.
        if resp.status_code == 400 and "parse" in resp.text.lower():
            plain = re.sub(r"<[^>]+>", "", html_message)
            resp = requests.post(url, json={"chat_id": chat_id, "text": plain}, timeout=15)
            if resp.status_code == 200 and resp.json().get("ok"):
                logger.warning("Telegram alert to %s sent as PLAIN TEXT (HTML parse failed)", name)
                return True
        logger.warning(
            "Telegram alert to %s failed: HTTP %d — %s",
            name, resp.status_code, resp.text[:300],
        )
        return False
    except Exception as exc:
        logger.error("Telegram alert to %s raised exception: %s", name, exc)
        return False


def _email_configured() -> bool:
    return bool(os.environ.get("EMAIL_ADDRESS") and os.environ.get("EMAIL_APP_PASSWORD"))


def send_email(html_message: str) -> bool:
    """
    Send one alert via Gmail SMTP — the backup channel for when Telegram is
    unreachable (e.g. Airtel DNS/IP-blocks api.telegram.org). Gmail SMTP is not
    blocked. No-op (returns False) unless EMAIL_ADDRESS + EMAIL_APP_PASSWORD are
    set in the environment. Sends to the same address it sends from.
    """
    addr = os.environ.get("EMAIL_ADDRESS", "")
    pw   = os.environ.get("EMAIL_APP_PASSWORD", "")
    if not addr or not pw:
        return False
    plain = re.sub(r"<[^>]+>", "", html_message).strip()
    first = plain.splitlines()[0] if plain else "alert"
    msg = EmailMessage()
    msg["Subject"] = "[Trading Bot] " + first[:90]
    msg["From"] = addr
    msg["To"] = addr
    msg.set_content(plain)
    # Retry transient failures (e.g. the 2026-06-19 DNS blip that dropped an alert).
    for attempt in range(3):
        try:
            with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as s:
                s.starttls()
                s.login(addr, pw)
                s.send_message(msg)
            logger.info("Email alert sent to %s", addr)
            return True
        except Exception as exc:
            if attempt < 2:
                logger.warning("Email send attempt %d failed (%s) — retrying", attempt + 1, exc)
                time.sleep(3)
            else:
                logger.error("Email send failed after retries: %s", exc)
    return False


def flush(timeout: float = 30.0) -> None:
    """Block until the alert queue drains — for one-shot scripts that would
    otherwise exit and kill the daemon sender thread mid-send."""
    deadline = time.time() + timeout
    while not _alert_queue.empty() and time.time() < deadline:
        time.sleep(0.5)
    time.sleep(3)   # grace for the in-flight Telegram + email send to finish


def _sender_worker() -> None:
    """
    Background daemon thread: drain _alert_queue and send via Telegram.
    One retry after 60 s; if that also fails, fall back to email so a Telegram
    outage (Airtel block) doesn't silently drop your reports.
    """
    while True:
        try:
            recipient, html_message, attempt = _alert_queue.get()
            tg_ok = _send_to_recipient(recipient, html_message)

            # Email goes out IN PARALLEL with Telegram (both channels every alert),
            # once per message — only on the first attempt, so the Telegram retry
            # below doesn't double-email. No-op until EMAIL_ADDRESS + EMAIL_APP_PASSWORD
            # are set in .env.
            if attempt == 0 and _email_configured():
                send_email(html_message)

            if not tg_ok and attempt == 0:
                # Telegram failed — retry it once (email already went, if configured)
                t = threading.Timer(
                    60.0, _alert_queue.put, args=[(recipient, html_message, 1)]
                )
                t.daemon = True
                t.start()
            elif not tg_ok:
                logger.warning(
                    "Telegram delivery failed for %s after retry (email %s)",
                    recipient.get("name"),
                    "sent" if _email_configured() else "NOT configured — set EMAIL_* in .env",
                )
        except Exception as exc:
            logger.error("Alert sender worker error: %s", exc)


# Start once at module load
_sender_thread = threading.Thread(target=_sender_worker, daemon=True, name="alert-sender")
_sender_thread.start()


# ---------------------------------------------------------------------------
# Telegram command listener — STOP / PAUSE / RESUME / STATUS
# ---------------------------------------------------------------------------

def _get_owner_chat_id() -> str:
    """Return the owner's chat_id from alerts_config.json, or '' if not set."""
    path = Path(config.ALERTS_CONFIG_FILE)
    if not path.exists():
        return ""
    try:
        with path.open() as fh:
            data = json.load(fh)
        return str(data.get("owner_chat_id", ""))
    except Exception:
        return ""


def _send_reply(chat_id: str, html: str) -> None:
    token = _bot_token()
    if not token:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": html, "parse_mode": "HTML"},
            timeout=10,
        )
    except Exception as exc:
        logger.error("Command reply failed: %s", exc)


def _handle_command(chat_id: str, text: str) -> None:
    global _paused

    # All commands and chat are restricted to the owner for security.
    # FAIL CLOSED: if owner_chat_id is missing/unreadable, nobody gets access —
    # otherwise anyone who finds the bot could chat and change risk params.
    owner = _get_owner_chat_id()
    if not owner:
        logger.warning(
            "owner_chat_id not set in %s — ignoring message from chat_id=%s "
            "(set owner_chat_id to enable Telegram commands)",
            config.ALERTS_CONFIG_FILE, chat_id,
        )
        return
    if chat_id != owner:
        logger.debug("Ignoring message from non-owner chat_id=%s", chat_id)
        return

    cmd = text.strip().lower().lstrip("/")

    if cmd in ("stop", "pause"):
        _paused = True
        _send_reply(chat_id, "⏸ <b>Bot PAUSED</b> — no new trades will be placed.\nSend /resume to continue.")
        logger.info("Bot paused via Telegram command (chat_id=%s)", chat_id)

    elif cmd == "resume":
        _paused = False
        _send_reply(chat_id, "▶️ <b>Bot RESUMED</b> — trading is active.")
        logger.info("Bot resumed via Telegram command (chat_id=%s)", chat_id)

    elif cmd == "status":
        try:
            import journal as _j
            import risk_manager as _rm
            pnl = _rm.get_today_pnl()
            summary = _j.get_daily_summary()
            open_trades = _j.get_open_trades()
            state_str = "⏸ PAUSED" if _paused else "▶️ ACTIVE"
            lines = [
                f"📊 <b>Bot Status — {state_str}</b>",
                f"💰 P&amp;L today: ₹{pnl.get('realized_pnl', 0):+.2f}",
                f"📈 Trades: {summary.get('total', 0)} "
                f"({summary.get('wins', 0)}W / {summary.get('losses', 0)}L)",
                f"🔓 Open positions: {len(open_trades)}",
            ]
            _send_reply(chat_id, "\n".join(lines))
        except Exception as exc:
            _send_reply(chat_id, f"Status error: {exc}")

    elif cmd in ("help", ""):
        _send_reply(
            chat_id,
            "🤖 <b>Commands:</b>\n"
            "/pause — stop new trades\n"
            "/resume — resume trading\n"
            "/status — current P&amp;L and positions\n"
            "/stop — same as pause\n\n"
            "Or just type naturally:\n"
            "<i>\"reduce position size to 15%\"</i>\n"
            "<i>\"stop trading after 12pm\"</i>\n"
            "<i>\"max 2 positions today\"</i>",
        )

    else:
        # Free-text — route to Claude NLP handler if registered
        if _nlp_command_callback:
            try:
                _nlp_command_callback(chat_id, text.strip())
            except Exception as exc:
                logger.error("NLP command handler error: %s", exc)
                _send_reply(chat_id, "Sorry, I couldn't process that request.")
        else:
            _send_reply(chat_id, "Unknown command. Send /help for options.")


def _poll_commands() -> None:
    """
    Long-poll Telegram getUpdates in a background daemon thread.
    Handles /stop, /pause, /resume, /status commands from any recipient.
    """
    global _cmd_update_offset
    token = _bot_token()
    if not token:
        logger.debug("No TELEGRAM_BOT_TOKEN — command polling disabled")
        return

    logger.info("Telegram command listener started")
    while True:
        try:
            resp = requests.get(
                f"https://api.telegram.org/bot{token}/getUpdates",
                params={"offset": _cmd_update_offset + 1, "timeout": 20},
                timeout=30,
            )
            if resp.status_code == 200:
                for update in resp.json().get("result", []):
                    _cmd_update_offset = update["update_id"]
                    msg = update.get("message", {})
                    text = msg.get("text", "")
                    chat_id = str(msg.get("chat", {}).get("id", ""))
                    if text and chat_id:
                        _handle_command(chat_id, text)
        except requests.exceptions.Timeout:
            pass  # expected during long-poll wait
        except Exception as exc:
            logger.error("Command poll error: %s", exc)
            time.sleep(15)


_cmd_thread = threading.Thread(target=_poll_commands, daemon=True, name="tg-commands")
_cmd_thread.start()


_DIV = "─" * 30


def _format_message(
    event: str,
    detail: str,
    severity: str,
    pnl_today: Optional[float] = None,
) -> str:
    icon = {"CRITICAL": "🚨", "WARNING": "⚠️", "INFO": "📊"}.get(severity, "ℹ️")
    now_ist = datetime.now(IST).strftime("%H:%M IST · %d %b")

    def _esc(s: str) -> str:
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    pnl_line = (
        f"\n💰 P&amp;L today: <b>₹{pnl_today:+,.2f}</b>" if pnl_today is not None else ""
    )
    footer = ""
    if severity == "CRITICAL":
        footer = "\n⚡ <i>Immediate action required</i>"
    elif severity == "WARNING":
        footer = "\n⚡ <i>Review recommended</i>"

    return (
        f"{icon} <b>{_esc(event)}</b>\n"
        f"<code>{_DIV}</code>\n"
        f"{_esc(detail)}"
        f"{pnl_line}"
        f"{footer}\n"
        f"<i>{now_ist}</i>"
    )


def send_alert(
    event: str,
    detail: str,
    severity: str = "INFO",
    pnl_today: Optional[float] = None,
) -> None:
    """Enqueue a Telegram alert — returns immediately, never blocks."""
    try:
        recipients = _load_recipients()
        if not recipients:
            logger.warning("No alert recipients configured; skipping alert: %s", event)
            return
        html_message = _format_message(event, detail, severity, pnl_today)
        logger.info("Queuing %s alert: %s", severity, event)
        for recipient in recipients:
            _alert_queue.put((recipient, html_message, 0))
    except Exception as exc:
        logger.error("send_alert raised unexpected exception: %s", exc)


def send_daily_summary(summary_html: str) -> None:
    """Enqueue a pre-formatted HTML daily summary — returns immediately."""
    try:
        recipients = _load_recipients()
        if not recipients:
            return
        for recipient in recipients:
            _alert_queue.put((recipient, summary_html, 0))
    except Exception as exc:
        logger.error("send_daily_summary raised unexpected exception: %s", exc)


def flush_retry_queue() -> None:
    """No-op — retries are handled internally by the background sender thread."""
    pass
