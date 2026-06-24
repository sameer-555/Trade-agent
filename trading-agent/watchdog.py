"""
watchdog.py — External health monitor for the trading bot.

Runs as a SEPARATE process (via cron) so it survives the exact failure the bot
can't report itself: a frozen worker. The bot can't Telegram you when it's
hung — the part that sends alerts is the part that's frozen. This watchdog,
running independently, fills that gap.

What it does (all driven off one cron entry, every 5 min, all day):
  1. Pre-market reminder (~08:45 IST, Mon-Fri): if the bot isn't running,
     "time to start the bot" — so you don't forget and lose the morning.
  2. Market-hours health check (09:35-15:00 IST, Mon-Fri):
       - process dead / pid stale            -> "BOT DOWN"
       - last cycle older than STALE_MINUTES  -> "BOT FROZEN" (the 524-hang case)
     Re-alerts every RENOTIFY_MINUTES while still bad; sends one "recovered"
     when it comes back.

Design rules:
  - Stdlib + requests only. No bot imports — must not share the bot's failure modes.
  - All timing computed in IST internally, so it's correct regardless of the
    Mac's system timezone (cron fires on system time; the script gates precisely).
  - Reuses the bot's own TELEGRAM_BOT_TOKEN (.env) and owner_chat_id
    (alerts_config.json) — nothing new to configure.

Install (one line in `crontab -e`):
  */5 * * * * cd /Users/sameer/Trading-Bot/trading-agent && venv/bin/python watchdog.py >> watchdog.log 2>&1
"""

import json
import os
from datetime import datetime, time as dtime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

IST = ZoneInfo("Asia/Kolkata")
BOT_DIR = Path(__file__).resolve().parent

# --- Tunables ---------------------------------------------------------------
STALE_MINUTES     = 14    # cycles run every 5 min; >14 min stale = frozen (allows one miss + slack)
RENOTIFY_MINUTES  = 30    # while still bad, repeat the alert at most this often
CHECK_START       = dtime(9, 35)   # after the 9:15-9:30 open-skip + first real cycle
CHECK_END         = dtime(15, 0)   # squareoff is 15:00; after that, idle is expected
REMIND_START      = dtime(8, 40)
REMIND_END        = dtime(8, 50)

_STATE_FILE = BOT_DIR / "watchdog_state.json"
_PID_FILE   = BOT_DIR / "bot.pid"
_BOT_STATE  = BOT_DIR / "bot_state.json"


# --- Telegram ---------------------------------------------------------------

def _load_env(key: str) -> str:
    """Read a key from the environment or the bot's .env file."""
    val = os.environ.get(key, "")
    if val:
        return val
    env = BOT_DIR / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line.startswith(f"{key}="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def _load_env_token() -> str:
    return _load_env("TELEGRAM_BOT_TOKEN")


def _send_email(text: str) -> bool:
    """Email backup — used when Telegram is unreachable (Airtel block)."""
    import smtplib
    from email.message import EmailMessage
    addr = _load_env("EMAIL_ADDRESS")
    pw   = _load_env("EMAIL_APP_PASSWORD")
    if not addr or not pw:
        return False
    try:
        import re as _re
        plain = _re.sub(r"<[^>]+>", "", text).strip()
        msg = EmailMessage()
        msg["Subject"] = "[Trading Bot Watchdog] " + (plain.splitlines()[0][:80] if plain else "alert")
        msg["From"] = addr
        msg["To"] = addr
        msg.set_content(plain)
        with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as s:
            s.starttls(); s.login(addr, pw); s.send_message(msg)
        print(f"[watchdog] EMAIL sent: {plain[:60]}")
        return True
    except Exception as exc:
        print(f"[watchdog] email send error: {exc}")
        return False


def _owner_chat_id() -> str:
    try:
        data = json.loads((BOT_DIR / "alerts_config.json").read_text())
        return str(data.get("owner_chat_id", "")) or str(
            (data.get("recipients") or [{}])[0].get("chat_id", "")
        )
    except Exception:
        return ""


def _send(text: str) -> bool:
    """Send via Telegram; if that fails (e.g. Airtel block), fall back to email."""
    token = _load_env_token()
    chat_id = _owner_chat_id()
    tg_ok = False
    if token and chat_id:
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
                timeout=15,
            )
            tg_ok = r.status_code == 200 and r.json().get("ok")
            print(f"[watchdog] telegram {'sent' if tg_ok else 'FAILED'}: {text[:80]}")
        except Exception as exc:
            print(f"[watchdog] telegram send error: {exc}")
    if tg_ok:
        return True
    # Telegram unavailable — try email backup so a down/frozen bot still reaches you.
    return _send_email(text)


# --- State (anti-spam) ------------------------------------------------------

def _load_state() -> dict:
    try:
        return json.loads(_STATE_FILE.read_text())
    except Exception:
        return {}


def _save_state(state: dict) -> None:
    try:
        _STATE_FILE.write_text(json.dumps(state, indent=2))
    except Exception as exc:
        print(f"[watchdog] could not save state: {exc}")


# --- Health probes ----------------------------------------------------------

def _bot_running() -> bool:
    """True if the PID in bot.pid is a live process."""
    try:
        pid = int(_PID_FILE.read_text().strip())
    except Exception:
        return False
    try:
        os.kill(pid, 0)   # signal 0 = liveness probe, doesn't actually signal
        return True
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return True   # exists but owned by another user — still alive


def _cycle_age_minutes(now_ist: datetime):
    """Minutes since the bot's last agent cycle, or None if unreadable."""
    try:
        data = json.loads(_BOT_STATE.read_text())
        last = data.get("last_cycle_ist")
        if not last:
            return None
        dt = datetime.fromisoformat(last)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=IST)
        return (now_ist - dt).total_seconds() / 60.0
    except Exception:
        return None


# --- Main logic -------------------------------------------------------------

def _emit(status: str, message: str, now_ist: datetime) -> None:
    """Send `message`, throttled: only on status change or every RENOTIFY_MINUTES."""
    state = _load_state()
    last_status = state.get("status")
    last_ts_str = state.get("last_alert_ist")
    due = True
    if last_status == status and last_ts_str:
        try:
            elapsed = (now_ist - datetime.fromisoformat(last_ts_str)).total_seconds() / 60.0
            due = elapsed >= RENOTIFY_MINUTES
        except Exception:
            due = True
    if due:
        if _send(message):
            _save_state({"status": status, "last_alert_ist": now_ist.isoformat()})
    else:
        # keep status current without re-alerting
        state["status"] = status
        _save_state(state)


def _clear_to_ok(now_ist: datetime) -> None:
    """If we were previously alerting, send one recovery note and reset."""
    state = _load_state()
    if state.get("status") in ("down", "frozen"):
        _send("✅ <b>Bot recovered</b> — cycles are running again.")
    _save_state({"status": "ok", "last_alert_ist": now_ist.isoformat()})


def main() -> None:
    now = datetime.now(IST)
    if now.weekday() > 4:   # Sat/Sun — NSE closed
        return
    t = now.time()
    running = _bot_running()

    # 1. Pre-market reminder
    if REMIND_START <= t < REMIND_END:
        if not running:
            state = _load_state()
            if state.get("reminded_date") != now.date().isoformat():
                if _send("📲 <b>Market opens in ~30 min</b> — start the trading bot and complete the Kite login."):
                    state["reminded_date"] = now.date().isoformat()
                    _save_state(state)
        return

    # 2. Market-hours health check
    if not (CHECK_START <= t <= CHECK_END):
        return

    if not running:
        _emit("down", "🚨 <b>BOT DOWN</b> during market hours — process is not running. "
                      "Restart it and complete the Kite login.", now)
        return

    age = _cycle_age_minutes(now)
    if age is None:
        _emit("frozen", "⚠️ <b>Bot state unreadable</b> — running but no recent cycle timestamp. "
                        "Check it manually.", now)
        return
    if age > STALE_MINUTES:
        _emit("frozen",
              f"🧊 <b>BOT FROZEN</b> — last cycle was {age:.0f} min ago "
              f"(threshold {STALE_MINUTES}). Likely a wedged Kite MCP connection. "
              f"Restart it and re-login.", now)
        return

    _clear_to_ok(now)


if __name__ == "__main__":
    main()
