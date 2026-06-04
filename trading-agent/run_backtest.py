#!/usr/bin/env python3
"""
run_backtest.py — CLI entry point for the backtesting framework.

Usage:
    python run_backtest.py                          # default symbols, 1y, 15m
    python run_backtest.py --symbols RELIANCE TCS  # specific symbols
    python run_backtest.py --interval 1d           # daily bars
    python run_backtest.py --days 365              # lookback window
    python run_backtest.py --strategy RSI_Reversal # single strategy
    python run_backtest.py --top 5                 # show only top 5 by Sharpe
    python run_backtest.py --export results.csv    # save full results
"""

import argparse
import logging
import sys
from datetime import date, timedelta
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).parent))

from backtest.data import load_universe
from backtest.engine import run_all, aggregate_by_strategy
from backtest.strategies import ALL_STRATEGIES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_backtest")

# Default Nifty 50 symbols (NSE)
DEFAULT_SYMBOLS = [
    "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK",
    "HINDUNILVR", "SBIN", "BAJFINANCE", "BHARTIARTL", "ITC",
    "KOTAKBANK", "LT", "HCLTECH", "AXISBANK", "ASIANPAINT",
    "MARUTI", "SUNPHARMA", "TITAN", "ULTRACEMCO", "NESTLEIND",
]


def _make_table(df) -> str:
    """Format DataFrame as a plain-text table."""
    import math
    display = df.copy()
    for col in display.select_dtypes(include="float").columns:
        display[col] = display[col].apply(
            lambda v: "∞" if isinstance(v, float) and math.isinf(v) else v
        )
    try:
        from tabulate import tabulate
        return tabulate(display.reset_index(), headers="keys", tablefmt="rounded_outline", floatfmt=".2f")
    except ImportError:
        return display.to_string()


def main():
    parser = argparse.ArgumentParser(description="Backtest multiple strategies on NSE stocks")
    parser.add_argument("--symbols", nargs="+", default=None, metavar="SYM",
                        help="NSE symbols to test (default: 20 Nifty50 stocks)")
    parser.add_argument("--interval", default="15m", choices=["15m", "1d"],
                        help="Bar interval (default: 15m)")
    parser.add_argument("--days", type=int, default=365,
                        help="Lookback in days (default: 365; 15m capped at 60 by yfinance)")
    parser.add_argument("--strategy", default=None,
                        help="Run only this strategy by name")
    parser.add_argument("--top", type=int, default=None,
                        help="Show only top N strategies by Sharpe")
    parser.add_argument("--capital", type=float, default=100_000,
                        help="Starting capital in ₹ (default: 100000)")
    parser.add_argument("--export", default=None, metavar="FILE",
                        help="Export full per-symbol results to CSV")
    parser.add_argument("--verbose", action="store_true",
                        help="Debug logging")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    symbols = args.symbols or DEFAULT_SYMBOLS
    end = date.today()
    start = end - timedelta(days=args.days)

    # Select strategies
    strategies = ALL_STRATEGIES
    if args.strategy:
        strategies = [s for s in ALL_STRATEGIES if s.name == args.strategy]
        if not strategies:
            names = [s.name for s in ALL_STRATEGIES]
            logger.error("Strategy '%s' not found. Available: %s", args.strategy, ", ".join(names))
            sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  Backtest Configuration")
    print(f"{'='*60}")
    print(f"  Symbols      : {len(symbols)} ({', '.join(symbols[:5])}{'...' if len(symbols) > 5 else ''})")
    print(f"  Interval     : {args.interval}")
    print(f"  Period       : {start} → {end} ({args.days} days)")
    print(f"  Strategies   : {len(strategies)}")
    print(f"  Capital      : ₹{args.capital:,.0f}")
    print(f"{'='*60}\n")

    # Load data
    logger.info("Loading market data for %d symbols...", len(symbols))
    data = load_universe(symbols, interval=args.interval, start=start, end=end)

    if not data:
        logger.error("No data loaded. Check your symbols, interval, or internet connection.")
        sys.exit(1)

    loaded_syms = list(data.keys())
    logger.info("Data loaded for %d/%d symbols: %s", len(loaded_syms), len(symbols),
                ", ".join(loaded_syms[:8]) + ("..." if len(loaded_syms) > 8 else ""))

    # Run backtests
    logger.info("Running %d strategies × %d symbols = %d backtests...",
                len(strategies), len(data), len(strategies) * len(data))

    summaries = run_all(strategies, data, initial_capital=args.capital)

    if not summaries:
        logger.error("No backtest results generated.")
        sys.exit(1)

    # Aggregate by strategy
    agg = aggregate_by_strategy(summaries)

    if args.top:
        agg = agg.head(args.top)

    print("\n" + "="*60)
    print("  STRATEGY COMPARISON (averaged across symbols)")
    print("="*60)
    print(_make_table(agg))

    # Per-symbol detail for best strategy
    if len(agg) > 0:
        best = agg.index[0]
        detail = [s for s in summaries if s["strategy"] == best]
        if detail:
            import pandas as pd
            detail_df = pd.DataFrame(detail).set_index("symbol").drop(columns=["strategy"], errors="ignore")
            detail_df = detail_df.sort_values("sharpe", ascending=False)
            print(f"\nTop strategy '{best}' — per-symbol breakdown:")
            print(_make_table(detail_df))

    # Export full results
    if args.export:
        import pandas as pd
        pd.DataFrame(summaries).to_csv(args.export, index=False)
        logger.info("Full results exported to %s", args.export)

    # Strategy ranking summary
    print("\n" + "="*60)
    print("  RANKING SUMMARY (by Sharpe Ratio)")
    print("="*60)
    for rank, (strat, row) in enumerate(agg.iterrows(), 1):
        sharpe = row.get("sharpe", 0)
        ret = row.get("total_return_pct", 0)
        wr = row.get("win_rate", 0)
        dd = row.get("max_drawdown_pct", 0)
        print(f"  {rank:2d}. {strat:<22} Sharpe={sharpe:+.2f}  Return={ret:+.1f}%  "
              f"WinRate={wr:.0f}%  MaxDD={dd:.1f}%")

    print()


if __name__ == "__main__":
    main()
