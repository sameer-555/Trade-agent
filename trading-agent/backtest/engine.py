"""
backtest/engine.py — Event-driven backtest simulation engine.

Simulates bar-by-bar execution with:
  - Realistic fills: entry on next-bar open after signal
  - Stop-loss and target exits (checked on same bar's High/Low)
  - EOD (end-of-day) forced exit for intraday strategies
  - Position sizing: fixed capital fraction per trade
  - Commission: 0.03% per side (typical Zerodha + NSE charges)
  - One open position at a time per symbol

Output metrics per strategy:
  Total return, CAGR, Sharpe, Max Drawdown, Win Rate,
  Profit Factor, Avg trade, Total trades, Expectancy
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, time
from typing import Optional

import numpy as np
import pandas as pd

COMMISSION = 0.0003          # 0.03% per side
INITIAL_CAPITAL = 100_000.0  # ₹1 lakh
POSITION_SIZE_FRAC = 0.10    # 10% of equity per trade
EOD_EXIT_TIME = time(15, 15) # force-exit open positions by 3:15 PM IST


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Trade:
    symbol: str
    entry_time: pd.Timestamp
    entry_price: float
    quantity: int
    stop_loss: float
    target: float
    direction: int  # +1 long, -1 short (short not supported, placeholder)

    exit_time: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: str = ""  # "target" | "stop" | "signal" | "eod"

    @property
    def pnl(self) -> float:
        if self.exit_price is None:
            return 0.0
        gross = (self.exit_price - self.entry_price) * self.quantity * self.direction
        cost = (self.entry_price + self.exit_price) * self.quantity * COMMISSION
        return gross - cost

    @property
    def pnl_pct(self) -> float:
        if self.entry_price == 0:
            return 0.0
        return self.pnl / (self.entry_price * self.quantity)


@dataclass
class BacktestResult:
    strategy_name: str
    symbol: str
    trades: list[Trade] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)

    def summary(self) -> dict:
        if not self.trades:
            return {
                "strategy": self.strategy_name,
                "symbol": self.symbol,
                "total_trades": 0,
                "win_rate": 0.0,
                "total_return_pct": 0.0,
                "cagr_pct": 0.0,
                "sharpe": 0.0,
                "max_drawdown_pct": 0.0,
                "profit_factor": 0.0,
                "avg_trade_pct": 0.0,
                "expectancy": 0.0,
            }

        closed = [t for t in self.trades if t.exit_price is not None]
        if not closed:
            return self.summary()  # no closed trades yet

        pnls = [t.pnl for t in closed]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        win_rate = len(wins) / len(closed)

        gross_profit = sum(wins) if wins else 0.0
        gross_loss = abs(sum(losses)) if losses else 0.0
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0.0)

        eq = self.equity_curve
        total_return = (eq[-1] / eq[0] - 1) * 100 if eq else 0.0

        # CAGR
        if len(closed) >= 2:
            start_t = closed[0].entry_time
            end_t = closed[-1].exit_time or closed[-1].entry_time
            years = max((end_t - start_t).days / 365.0, 1 / 365)
            cagr = ((eq[-1] / eq[0]) ** (1 / years) - 1) * 100 if eq else 0.0
        else:
            cagr = 0.0

        # Sharpe (daily returns from equity curve)
        if len(eq) > 1:
            eq_arr = np.array(eq)
            daily_ret = np.diff(eq_arr) / eq_arr[:-1]
            sharpe = (daily_ret.mean() / daily_ret.std()) * math.sqrt(252) if daily_ret.std() > 0 else 0.0
        else:
            sharpe = 0.0

        # Max drawdown
        if eq:
            eq_arr = np.array(eq)
            peak = np.maximum.accumulate(eq_arr)
            drawdown = (eq_arr - peak) / peak
            max_dd = drawdown.min() * 100
        else:
            max_dd = 0.0

        avg_trade_pct = np.mean([t.pnl_pct * 100 for t in closed]) if closed else 0.0
        expectancy = np.mean(pnls) if pnls else 0.0

        return {
            "strategy": self.strategy_name,
            "symbol": self.symbol,
            "total_trades": len(closed),
            "win_rate": round(win_rate * 100, 1),
            "total_return_pct": round(total_return, 2),
            "cagr_pct": round(cagr, 2),
            "sharpe": round(sharpe, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "profit_factor": round(profit_factor, 2),
            "avg_trade_pct": round(avg_trade_pct, 2),
            "expectancy": round(expectancy, 2),
        }


# ---------------------------------------------------------------------------
# Core simulation
# ---------------------------------------------------------------------------

def run_backtest(
    strategy,
    df: pd.DataFrame,
    symbol: str,
    initial_capital: float = INITIAL_CAPITAL,
) -> BacktestResult:
    """
    Simulate one strategy on one symbol's OHLCV DataFrame.
    Returns a BacktestResult with trades and equity curve.
    """
    result = BacktestResult(strategy_name=strategy.name, symbol=symbol)

    try:
        sig_df = strategy.generate_signals(df)
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning(
            "Signal generation failed for %s / %s: %s", strategy.name, symbol, exc
        )
        return result

    capital = initial_capital
    open_trade: Optional[Trade] = None
    equity_curve = [capital]

    bars = sig_df.iterrows()
    rows = list(bars)

    for i, (ts, row) in enumerate(rows):
        close = float(row["Close"])
        high = float(row["High"])
        low = float(row["Low"])
        signal = int(row.get("signal", 0))
        sl_price = float(row.get("stop_loss", np.nan))
        tgt_price = float(row.get("target", np.nan))
        is_intraday = hasattr(ts, "time")

        # ---- Manage open position ----
        if open_trade is not None:
            exited = False

            # Check stop-loss hit (long only)
            if open_trade.direction == 1 and not math.isnan(open_trade.stop_loss):
                if low <= open_trade.stop_loss:
                    open_trade.exit_price = open_trade.stop_loss
                    open_trade.exit_time = ts
                    open_trade.exit_reason = "stop"
                    capital += open_trade.pnl
                    result.trades.append(open_trade)
                    open_trade = None
                    exited = True

            # Check target hit
            if not exited and open_trade is not None and not math.isnan(open_trade.target):
                if high >= open_trade.target:
                    open_trade.exit_price = open_trade.target
                    open_trade.exit_time = ts
                    open_trade.exit_reason = "target"
                    capital += open_trade.pnl
                    result.trades.append(open_trade)
                    open_trade = None
                    exited = True

            # EOD exit for intraday data
            if not exited and open_trade is not None and is_intraday:
                if ts.time() >= EOD_EXIT_TIME:
                    open_trade.exit_price = close
                    open_trade.exit_time = ts
                    open_trade.exit_reason = "eod"
                    capital += open_trade.pnl
                    result.trades.append(open_trade)
                    open_trade = None
                    exited = True

            # Exit on sell signal from strategy
            if not exited and open_trade is not None and signal == -1:
                open_trade.exit_price = close
                open_trade.exit_time = ts
                open_trade.exit_reason = "signal"
                capital += open_trade.pnl
                result.trades.append(open_trade)
                open_trade = None

        # ---- Enter new position ----
        if open_trade is None and signal == 1 and capital > 0:
            # Entry on next bar open
            if i + 1 < len(rows):
                next_ts, next_row = rows[i + 1]
                entry_price = float(next_row["Open"])
                position_value = capital * POSITION_SIZE_FRAC
                qty = max(1, int(position_value // entry_price))
                cost = entry_price * qty * (1 + COMMISSION)
                if cost <= capital:
                    sl = sl_price if not math.isnan(sl_price) else entry_price * 0.97
                    tgt = tgt_price if not math.isnan(tgt_price) else entry_price * 1.04
                    open_trade = Trade(
                        symbol=symbol,
                        entry_time=next_ts,
                        entry_price=entry_price,
                        quantity=qty,
                        stop_loss=sl,
                        target=tgt,
                        direction=1,
                    )
                    capital -= entry_price * qty * COMMISSION  # deduct commission on entry

        equity_curve.append(capital + (open_trade.entry_price * open_trade.quantity if open_trade else 0))

    # Force-close any remaining open position at last bar
    if open_trade is not None and rows:
        last_ts, last_row = rows[-1]
        open_trade.exit_price = float(last_row["Close"])
        open_trade.exit_time = last_ts
        open_trade.exit_reason = "eod"
        capital += open_trade.pnl
        result.trades.append(open_trade)
        equity_curve[-1] = capital

    result.equity_curve = equity_curve
    return result


# ---------------------------------------------------------------------------
# Multi-symbol, multi-strategy runner
# ---------------------------------------------------------------------------

def run_all(
    strategies: list,
    data: dict[str, pd.DataFrame],
    initial_capital: float = INITIAL_CAPITAL,
) -> list[dict]:
    """
    Run all strategies over all symbols.
    Returns list of summary dicts, one per (strategy, symbol) pair.
    """
    summaries = []
    for strategy in strategies:
        for symbol, df in data.items():
            result = run_backtest(strategy, df, symbol, initial_capital)
            summaries.append(result.summary())
    return summaries


def aggregate_by_strategy(summaries: list[dict]) -> pd.DataFrame:
    """
    Group per-(strategy,symbol) summaries into per-strategy averages.
    Useful when running across multiple symbols.
    """
    if not summaries:
        return pd.DataFrame()

    df = pd.DataFrame(summaries)
    numeric_cols = [
        "total_trades", "win_rate", "total_return_pct", "cagr_pct",
        "sharpe", "max_drawdown_pct", "profit_factor", "avg_trade_pct", "expectancy",
    ]
    available = [c for c in numeric_cols if c in df.columns]
    agg = df.groupby("strategy")[available].mean().round(2)
    agg["symbols_tested"] = df.groupby("strategy")["symbol"].count()
    agg = agg.sort_values("sharpe", ascending=False)
    return agg
