#!/usr/bin/env python3
"""Run ScalpV2 long+short backtest on 15m timeframe."""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.backtest.engine import run_backtest, yearly_breakdown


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


def main():
    print("Loading data...")
    df_15m = load_ohlcv("BTC/USDT", "15m")
    df_4h = load_ohlcv("BTC/USDT", "4h")
    print(f"  15m: {len(df_15m):,} bars  ({df_15m.index[0]} to {df_15m.index[-1]})")
    print(f"  4h:  {len(df_4h):,} bars  ({df_4h.index[0]} to {df_4h.index[-1]})")

    params = ScalpV2Params(
        ema_pullback=35,
        rsi_period=21,
        rsi_threshold=35,
        ema_fast=18,
        ema_slow=55,
        confluence_threshold=6,
    )

    strategy = ScalpV2(params=params)
    print(f"\nParams: EMA_pb={params.ema_pullback} RSI={params.rsi_period}/{params.rsi_threshold}"
          f" Exit={params.ema_fast}/{params.ema_slow} Conf>={params.confluence_threshold}")

    print("Preparing indicators...")
    df = strategy.prepare_data(df_15m, df_4h)

    print("Generating signals...")
    el, xl, es, xs = strategy.generate_signals(df)

    valid = df["adx_4h"].notna() & df["rsi"].notna()
    df = df[valid]
    el, xl, es, xs = el[valid], xl[valid], es[valid], xs[valid]

    positions = build_positions(el.values, xl.values, es.values, xs.values)
    n_long_bars = (positions == 1).sum()
    n_short_bars = (positions == -1).sum()
    print(f"  Long bars: {n_long_bars:,}  Short bars: {n_short_bars:,}  Flat bars: {(positions==0).sum():,}")

    print("\n" + "=" * 55)
    print("  ScalpV2  BTCUSDT 15m  Long+Short")
    print("=" * 55)

    leverages = [1, 2, 3, 5]
    results = {}

    for lev in leverages:
        r = run_backtest(df, positions, leverage=lev)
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

    print()


if __name__ == "__main__":
    main()
