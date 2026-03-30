#!/usr/bin/env python3
"""Test ATR-based stop-loss + equity curve stop to reduce 2022 losses."""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params
from src.backtest.engine import run_dual_backtest, yearly_breakdown


def build_positions_with_stoploss(
    entry: np.ndarray,
    exit_signal: np.ndarray,
    prices: np.ndarray,
    atr: np.ndarray,
    direction: int,  # +1 for long, -1 for short
    atr_stop_mult: float = 2.0,
    trailing: bool = False,
) -> np.ndarray:
    """Build positions with ATR-based stop-loss.

    direction=+1: long trades, stop below entry - atr_mult*ATR
    direction=-1: short trades, stop above entry + atr_mult*ATR
    """
    n = len(entry)
    pos = np.zeros(n, dtype=np.int8)
    state = 0
    entry_price = 0.0
    stop_price = 0.0
    best_price = 0.0

    for i in range(n):
        if state == direction:
            # Check stop-loss
            if direction == 1:
                stopped = prices[i] <= stop_price
                if trailing and prices[i] > best_price:
                    best_price = prices[i]
                    stop_price = best_price - atr_stop_mult * atr[i]
            else:
                stopped = prices[i] >= stop_price
                if trailing and prices[i] < best_price:
                    best_price = prices[i]
                    stop_price = best_price + atr_stop_mult * atr[i]

            if exit_signal[i] or stopped:
                state = 0
            else:
                pos[i] = direction
        else:
            if entry[i]:
                state = direction
                pos[i] = direction
                entry_price = prices[i]
                best_price = prices[i]
                if direction == 1:
                    stop_price = entry_price - atr_stop_mult * atr[i]
                else:
                    stop_price = entry_price + atr_stop_mult * atr[i]
    return pos


def compute_atr(df, period=14):
    """Compute ATR."""
    high, low, close = df["high"].values, df["low"].values, df["close"].values
    tr = np.maximum(
        high - low,
        np.maximum(
            np.abs(high - np.roll(close, 1)),
            np.abs(low - np.roll(close, 1)),
        ),
    )
    tr[0] = high[0] - low[0]
    # Wilder's smoothing
    alpha = 1.0 / period
    atr = np.zeros(len(tr))
    atr[0] = tr[0]
    for i in range(1, len(tr)):
        atr[i] = alpha * tr[i] + (1 - alpha) * atr[i - 1]
    return atr


def main():
    print("Loading data...")
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")

    long_params = ScalpV2Params(
        ema_pullback=63, rsi_period=28, rsi_threshold=30,
        ema_fast=63, ema_slow=300, confluence_threshold=6,
    )
    short_params = ScalpV2Params(
        ema_pullback=100, rsi_period=32, rsi_threshold=25,
        ema_fast=20, ema_slow=100, confluence_threshold=8,
    )

    # Get signals
    long_strat = ScalpV2(params=long_params)
    df_long = long_strat.prepare_data(df_5m, df_4h)
    el, xl, _, _ = long_strat.generate_signals(df_long)

    short_strat = ScalpV2(params=short_params)
    df_short = short_strat.prepare_data(df_5m, df_4h)
    _, _, es, xs = short_strat.generate_signals(df_short)

    valid = df_long["adx_4h"].notna() & df_long["rsi"].notna() & df_short["rsi"].notna()
    df = df_long[valid].copy()
    el, xl = el[valid].values, xl[valid].values
    es, xs = es[valid].values, xs[valid].values

    prices = df["close"].values
    atr = compute_atr(df, period=14)

    print(f"\n{'='*75}")
    print(f"  ATR Stop-Loss Test — ScalpV2 Dual-Stream 5m")
    print(f"{'='*75}")

    # Baseline
    from src.strategy.scalp_v2 import build_positions
    lp_base = build_positions(el, xl, np.zeros(len(el), dtype=bool), np.zeros(len(el), dtype=bool))
    sp_base = build_positions(np.zeros(len(es), dtype=bool), np.zeros(len(es), dtype=bool), es, xs)
    r_base = run_dual_backtest(df, lp_base, sp_base, leverage=1)
    yb_base = yearly_breakdown(r_base)

    print(f"\n  Baseline (no stop-loss):")
    print(f"    Total: {r_base.total_return_pct:>+8.1f}%  Sharpe: {r_base.sharpe:.2f}"
          f"  MaxDD: {r_base.max_drawdown_pct:.1f}%  Trades: {r_base.num_trades}")
    years_str = "  ".join(f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb_base.iterrows())
    print(f"    {years_str}")

    # Test ATR multipliers
    for atr_mult in [1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
        lp = build_positions_with_stoploss(el, xl, prices, atr, +1, atr_mult, trailing=False)
        sp = build_positions_with_stoploss(es, xs, prices, atr, -1, atr_mult, trailing=False)
        r = run_dual_backtest(df, lp, sp, leverage=1)
        yb = yearly_breakdown(r)
        years_str = "  ".join(f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb.iterrows())
        print(f"\n  ATR({atr_mult:.1f}x) fixed stop:")
        print(f"    Total: {r.total_return_pct:>+8.1f}%  Sharpe: {r.sharpe:.2f}"
              f"  MaxDD: {r.max_drawdown_pct:.1f}%  Trades: {r.num_trades}")
        print(f"    {years_str}")

    # Test trailing stops
    print(f"\n{'='*75}")
    print(f"  Trailing ATR Stop-Loss Test")
    print(f"{'='*75}")

    for atr_mult in [2.0, 3.0, 4.0, 5.0, 6.0]:
        lp = build_positions_with_stoploss(el, xl, prices, atr, +1, atr_mult, trailing=True)
        sp = build_positions_with_stoploss(es, xs, prices, atr, -1, atr_mult, trailing=True)
        r = run_dual_backtest(df, lp, sp, leverage=1)
        yb = yearly_breakdown(r)
        years_str = "  ".join(f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb.iterrows())
        print(f"\n  Trailing ATR({atr_mult:.1f}x):")
        print(f"    Total: {r.total_return_pct:>+8.1f}%  Sharpe: {r.sharpe:.2f}"
              f"  MaxDD: {r.max_drawdown_pct:.1f}%  Trades: {r.num_trades}")
        print(f"    {years_str}")


if __name__ == "__main__":
    main()
