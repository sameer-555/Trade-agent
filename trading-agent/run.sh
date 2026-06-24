#!/bin/bash
# run.sh — Launch the trading bot so macOS can't suspend it mid-session.
#
# Why this exists: the Mac's idle-sleep timer is 1 minute (`pmset -g | grep sleep`).
# The bot looks idle to macOS between 5-min cycles, so the laptop kept suspending
# the whole Python process — that was the "freeze" (entire morning lost on 2026-06-16).
# `caffeinate` holds a power assertion for as long as the bot runs and releases it
# automatically when the bot exits.
#
#   -d  prevent display sleep
#   -i  prevent system IDLE sleep   (this is the one that fixes the 1-min nap)
#   -m  prevent disk idle sleep
#   -s  prevent system sleep        (effective on AC power)
#   -u  declare the user active
#
# Usage:  ./run.sh
#
# IMPORTANT limits of caffeinate (read these):
#   • Keep the LID OPEN. Closing the lid (clamshell) forces sleep regardless of
#     caffeinate, unless the Mac is on AC power with an external display — or you
#     run `sudo pmset -a disablesleep 1` (remember to undo it with `... 0`).
#   • Prefer AC power. On battery, "maintenance sleep" is aggressive; -i keeps it
#     awake while the lid is open, but plugged-in + lid-open is the reliable setup.

cd "$(dirname "$0")" || exit 1

if [ ! -x "venv/bin/python" ]; then
    echo "venv/bin/python not found — run from the trading-agent dir with the venv set up."
    exit 1
fi

echo "Starting trading bot under caffeinate (Mac will stay awake while it runs)…"
echo "Keep the lid open. Press Ctrl-C to stop."
exec caffeinate -dimsu venv/bin/python main.py
