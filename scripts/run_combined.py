#!/usr/bin/env python3
"""Run ScalpV2 with independent long + short streams (separate params, 50/50 capital)."""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.backtest.engine import run_dual_backtest, yearly_breakdown


def build_long_short_positions(df, df_4h, long_params, short_params):
    """Build separate long and short position arrays."""
    long_strat = ScalpV2(params=long_params)
    df_long = long_strat.prepare_data(df, df_4h)
    el, xl, _, _ = long_strat.generate_signals(df_long)

    short_strat = ScalpV2(params=short_params)
    df_short = short_strat.prepare_data(df, df_4h)
    _, _, es, xs = short_strat.generate_signals(df_short)

    valid = df_long["adx_4h"].notna() & df_long["rsi"].notna() & df_short["rsi"].notna()
    df_out = df_long[valid].copy()
    el, xl = el[valid], xl[valid]
    es, xs = es[valid], xs[valid]

    # Build independently — no blocking between long and short
    long_pos = build_positions(el.values, xl.values,
                               np.zeros(len(el), dtype=bool), np.zeros(len(el), dtype=bool))
    short_pos = build_positions(np.zeros(len(es), dtype=bool), np.zeros(len(es), dtype=bool),
                                es.values, xs.values)
    return df_out, long_pos, short_pos


def print_result(r):
    print(f"  Total Return:    {r.total_return_pct:+,.1f}%")
    print(f"  Sharpe Ratio:    {r.sharpe:.2f}")
    print(f"  Max Drawdown:    {r.max_drawdown_pct:.1f}%")
    print(f"  Win Rate:        {r.win_rate:.1f}%")
    print(f"  Profit Factor:   {r.profit_factor:.2f}")
    print(f"  Total Trades:    {r.num_trades:,}")
    if len(r.trades) > 0:
        n_long = (r.trades["side"] == "long").sum()
        n_short = (r.trades["side"] == "short").sum()
        print(f"  Long/Short:      {n_long} / {n_short}")


def print_yearly(r):
    yb = yearly_breakdown(r)
    if yb.empty:
        return
    print(f"  {'Year':<6} {'Return':>9} {'Sharpe':>8} {'Max DD':>9} {'L/S':>8} {'WinRate':>8}")
    print(f"  {'─'*6} {'─'*9} {'─'*8} {'─'*9} {'─'*8} {'─'*8}")
    for _, row in yb.iterrows():
        print(
            f"  {int(row['year']):<6} {row['return_pct']:>+8.1f}% {row['sharpe']:>8.2f}"
            f" {row['max_dd_pct']:>8.1f}% {int(row['long']):>3}/{int(row['short']):<3}"
            f" {row['win_rate']:>7.1f}%"
        )


def run_timeframe(label, df_entry, df_4h, long_params, short_params):
    print(f"\n{'='*60}")
    print(f"  ScalpV2  BTCUSDT {label}  Dual-Stream (50/50 allocation)")
    print(f"{'='*60}")
    print(f"  Long:  EMA_pb={long_params.ema_pullback} RSI={long_params.rsi_period}/{long_params.rsi_threshold}"
          f" Exit={long_params.ema_fast}/{long_params.ema_slow} C>={long_params.confluence_threshold}")
    print(f"  Short: EMA_pb={short_params.ema_pullback} RSI={short_params.rsi_period}/{short_params.rsi_threshold}"
          f" Exit={short_params.ema_fast}/{short_params.ema_slow} C>={short_params.confluence_threshold}")

    df, long_pos, short_pos = build_long_short_positions(df_entry, df_4h, long_params, short_params)

    n_long = (long_pos == 1).sum()
    n_short = (short_pos == -1).sum()
    print(f"  Long bars: {n_long:,}  Short bars: {n_short:,}")

    leverages = [1, 2, 3, 5]
    results = {}
    for lev in leverages:
        r = run_dual_backtest(df, long_pos, short_pos, leverage=lev)
        results[lev] = r
        print(f"\n--- Leverage: {lev}x ---")
        print_result(r)

    print(f"\n--- Yearly Breakdown (1x) ---")
    print_yearly(results[1])

    print(f"\n--- Leverage Scaling ---")
    print(f"  {'Lev':>4} {'Return':>12} {'Max DD':>9} {'Sharpe':>8} {'PF':>6}")
    print(f"  {'─'*4} {'─'*12} {'─'*9} {'─'*8} {'─'*6}")
    for lev in leverages:
        r = results[lev]
        print(
            f"  {lev:>3}x {r.total_return_pct:>+11,.1f}% {r.max_drawdown_pct:>8.1f}%"
            f" {r.sharpe:>8.2f} {r.profit_factor:>5.2f}"
        )
    return results


def main():
    print("Loading data...")
    df_15m = load_ohlcv("BTC/USDT", "15m")
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")

    # ── 15m ────────────────────────────────────────────────────
    long_15m = ScalpV2Params(
        ema_pullback=35, rsi_period=21, rsi_threshold=35,
        ema_fast=18, ema_slow=55, confluence_threshold=6,
    )
    short_15m = ScalpV2Params(
        ema_pullback=50, rsi_period=21, rsi_threshold=35,
        ema_fast=10, ema_slow=40, confluence_threshold=7,
    )
    run_timeframe("15m", df_15m, df_4h, long_15m, short_15m)

    # ── 5m ─────────────────────────────────────────────────────
    long_5m = ScalpV2Params(
        ema_pullback=63, rsi_period=28, rsi_threshold=30,
        ema_fast=63, ema_slow=300, confluence_threshold=6,
    )
    short_5m = ScalpV2Params(
        ema_pullback=100, rsi_period=32, rsi_threshold=25,
        ema_fast=20, ema_slow=100, confluence_threshold=8,
    )
    run_timeframe("5m", df_5m, df_4h, long_5m, short_5m)

    print()


if __name__ == "__main__":
    main()
