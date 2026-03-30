#!/usr/bin/env python3
"""Strategy + HODL fallback: always in market, strategy signals enhance returns."""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.backtest.engine import run_backtest, yearly_breakdown, BacktestResult, _extract_trades, _sharpe, _max_drawdown, _periods_per_year


def hodl_metrics(df):
    ret = (df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100
    peak = df["close"].cummax()
    dd = ((df["close"] - peak) / peak).min() * 100
    log_ret = np.log(df["close"] / df["close"].shift(1)).dropna()
    ppy = int(365.25 * 24 * 3600 / df.index.to_series().diff().median().total_seconds())
    sharpe = float(log_ret.mean() / log_ret.std() * np.sqrt(ppy))
    return ret, dd, sharpe


def main():
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")
    hodl_ret, hodl_dd, hodl_sharpe = hodl_metrics(df_5m)

    long_params = ScalpV2Params(
        ema_pullback=63, rsi_period=28, rsi_threshold=30,
        ema_fast=63, ema_slow=300, confluence_threshold=6,
    )
    short_params = ScalpV2Params(
        ema_pullback=100, rsi_period=32, rsi_threshold=25,
        ema_fast=20, ema_slow=100, confluence_threshold=8,
    )

    long_strat = ScalpV2(params=long_params)
    df_long = long_strat.prepare_data(df_5m, df_4h)
    el, xl, _, _ = long_strat.generate_signals(df_long)

    short_strat = ScalpV2(params=short_params)
    df_short = short_strat.prepare_data(df_5m, df_4h)
    _, _, es, xs = short_strat.generate_signals(df_short)

    valid = df_long["adx_4h"].notna() & df_long["rsi"].notna() & df_short["rsi"].notna()
    df = df_long[valid].copy()
    el, xl = el[valid], xl[valid]
    es, xs = es[valid], xs[valid]

    long_pos = build_positions(
        el.values, xl.values,
        np.zeros(len(el), dtype=bool), np.zeros(len(el), dtype=bool),
    )
    short_pos = build_positions(
        np.zeros(len(es), dtype=bool), np.zeros(len(es), dtype=bool),
        es.values, xs.values,
    )
    combined = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)

    # Strategy variants
    # 1. Pure strategy (flat when no signal)
    strat_flat = combined.copy()

    # 2. HODL fallback (long when flat, strategy when signaled)
    strat_hodl = combined.copy()
    strat_hodl[strat_hodl == 0] = 1  # flat → long (HODL)

    # 3. Long-biased: flat → half long (50% HODL exposure when flat)
    strat_half = combined.copy()
    strat_half[strat_half == 0] = 0.5  # flat → 50% long

    pct_long = (combined > 0).mean() * 100
    pct_short = (combined < 0).mean() * 100
    pct_flat = (combined == 0).mean() * 100

    print(f"{'='*80}")
    print(f"  HODL Fallback Test — BTCUSDT 5m (2021-2026)")
    print(f"{'='*80}")
    print(f"  Signal exposure: {pct_long:.0f}% long, {pct_short:.0f}% short, {pct_flat:.0f}% flat")
    print(f"  HODL: {hodl_ret:+,.1f}%  MaxDD: {hodl_dd:.1f}%  Sharpe: {hodl_sharpe:.2f}")

    configs = [
        ("Strategy (flat=cash)", strat_flat),
        ("Strategy (flat=HODL)", strat_hodl),
        ("Strategy (flat=50% long)", strat_half),
    ]

    for label, pos in configs:
        r = run_backtest(df, pos, leverage=1)
        yb = yearly_breakdown(r)
        beats = "BEATS" if r.total_return_pct > hodl_ret else "loses"

        print(f"\n  {label}:")
        print(f"    Total: {r.total_return_pct:>+8.1f}% ({beats} HODL)  Sharpe: {r.sharpe:.2f}  MaxDD: {r.max_drawdown_pct:.1f}%  Trades: {r.num_trades}")

        print(f"    {'Year':<6} {'HODL':>9} {'Strat':>9} {'Δ':>8} {'Winner':>8}")
        print(f"    {'─'*6} {'─'*9} {'─'*9} {'─'*8} {'─'*8}")

        hodl_yb_rows = []
        for year in sorted(df.index.year.unique()):
            yr = df_5m[df_5m.index.year == year]
            if len(yr) > 0:
                h_ret = (yr["close"].iloc[-1] / yr["close"].iloc[0] - 1) * 100
                hodl_yb_rows.append({"year": year, "return_pct": h_ret})

        for hrow in hodl_yb_rows:
            yr = hrow["year"]
            h_ret = hrow["return_pct"]
            srow = yb[yb["year"] == yr]
            if len(srow) > 0:
                s_ret = srow.iloc[0]["return_pct"]
                delta = s_ret - h_ret
                winner = "STRAT" if s_ret > h_ret else "HODL"
                print(f"    {yr:<6} {h_ret:>+8.1f}% {s_ret:>+8.1f}% {delta:>+7.1f}% {winner:>8}")

    # Now the key question: leverage on the best approach
    print(f"\n{'='*80}")
    print(f"  Leverage Scaling — Best approaches vs HODL ({hodl_ret:+,.1f}%)")
    print(f"{'='*80}")

    for label, pos in configs:
        print(f"\n  {label}:")
        print(f"  {'Lev':>4} {'Return':>10} {'MaxDD':>8} {'Sharpe':>8} {'vs HODL':>9}")
        print(f"  {'─'*4} {'─'*10} {'─'*8} {'─'*8} {'─'*9}")
        for lev in [1, 2, 3]:
            r = run_backtest(df, pos, leverage=lev)
            beats = "BEATS" if r.total_return_pct > hodl_ret else "loses"
            print(f"  {lev:>3}x {r.total_return_pct:>+9.1f}% {r.max_drawdown_pct:>7.1f}% {r.sharpe:>8.2f}  {beats}")

    print()


if __name__ == "__main__":
    main()
