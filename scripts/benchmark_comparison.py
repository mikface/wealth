#!/usr/bin/env python3
"""Compare strategy vs HODL — the only benchmark that matters."""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.backtest.engine import run_dual_backtest, yearly_breakdown


def main():
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")

    # HODL benchmark
    first_price = df_5m["close"].iloc[0]
    last_price = df_5m["close"].iloc[-1]
    hodl_return = (last_price / first_price - 1) * 100
    print(f"BTC price: {first_price:,.0f} → {last_price:,.0f}")
    print(f"HODL return: {hodl_return:+,.1f}%")

    # HODL yearly
    print(f"\nHODL yearly:")
    for year in sorted(df_5m.index.year.unique()):
        yr_data = df_5m[df_5m.index.year == year]
        yr_ret = (yr_data["close"].iloc[-1] / yr_data["close"].iloc[0] - 1) * 100
        yr_peak = yr_data["close"].cummax()
        yr_dd = ((yr_data["close"] - yr_peak) / yr_peak).min() * 100
        print(f"  {year}: {yr_ret:>+8.1f}%  MaxDD: {yr_dd:.1f}%")

    # Current strategy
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

    print(f"\n{'='*70}")
    print(f"  Strategy vs HODL at different leverage levels")
    print(f"{'='*70}")

    for lev in [1, 2, 3, 5]:
        r = run_dual_backtest(df, long_pos, short_pos, leverage=lev)
        yb = yearly_breakdown(r)
        years_str = "  ".join(f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb.iterrows())
        beats_hodl = "✓" if r.total_return_pct > hodl_return else "✗"
        print(f"\n  {lev}x: {r.total_return_pct:>+10,.1f}% vs HODL {hodl_return:>+,.1f}% {beats_hodl}"
              f"  Sharpe={r.sharpe:.2f}  MaxDD={r.max_drawdown_pct:.1f}%")
        print(f"     {years_str}")

    # The real question: at what leverage does strategy beat HODL?
    print(f"\n\nTo beat HODL ({hodl_return:+,.1f}%), strategy needs leverage.")
    print(f"But HODL MaxDD was ~{-75:.0f}% (2022 crash).")
    print(f"A fair comparison accounts for HODL's drawdown too.")


if __name__ == "__main__":
    main()
