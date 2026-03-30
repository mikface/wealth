#!/usr/bin/env python3
"""Analyze ScalpV2 performance broken down by regime."""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.strategy.regime import train_regime_on_4h, align_regime_to_entry_tf
from src.backtest.engine import run_backtest, yearly_breakdown


def main():
    print("Loading data...")
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")

    # Train regime
    print("Training regime model...")
    model, regime_4h = train_regime_on_4h(df_4h, n_regimes=3, vol_window=24)
    regime_5m = align_regime_to_entry_tf(regime_4h, df_5m)

    # Build ScalpV2 positions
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
    regime = regime_5m[valid].values

    scalp_long = build_positions(
        el.values, xl.values,
        np.zeros(len(el), dtype=bool), np.zeros(len(el), dtype=bool),
    )
    scalp_short = build_positions(
        np.zeros(len(es), dtype=bool), np.zeros(len(es), dtype=bool),
        es.values, xs.values,
    )

    # Combined position (simple: long takes priority when conflicting)
    combined = np.where(scalp_long != 0, scalp_long, scalp_short).astype(np.float64)

    df["regime"] = regime

    # Analyze PnL by regime per year
    price_ret = df["close"].pct_change().fillna(0)
    pos_series = pd.Series(combined, index=df.index)
    bar_ret = pos_series.shift(1).fillna(0) * price_ret

    print(f"\n{'='*70}")
    print(f"  ScalpV2 Return Contribution by Regime (no fees)")
    print(f"{'='*70}")

    regime_labels = {0: "Quiet/Range", 1: "Trending", 2: "Volatile"}

    for year in sorted(df.index.year.unique()):
        year_mask = df.index.year == year
        print(f"\n  {year}:")
        total_ret = 0
        for r in range(3):
            mask = year_mask & (df["regime"].values == r)
            if mask.any():
                ret = bar_ret[mask].sum() * 100
                n_bars = mask.sum()
                n_trades_long = ((scalp_long[:-1] == 0) & (scalp_long[1:] == 1) & mask[1:]).sum()
                n_trades_short = ((scalp_short[:-1] == 0) & (scalp_short[1:] == -1) & mask[1:]).sum()
                pct_time = mask.sum() / year_mask.sum() * 100
                print(f"    R{r} ({regime_labels[r]:>11}): {ret:>+8.1f}%  "
                      f"({pct_time:4.0f}% of time, ~{n_trades_long}L/{n_trades_short}S trades)")
                total_ret += ret
        print(f"    {'Total':>17}: {total_ret:>+8.1f}%")

    # Now test: what if we BLOCK certain regimes?
    print(f"\n{'='*70}")
    print(f"  Gated ScalpV2: Block during different regimes (1x, with fees)")
    print(f"{'='*70}")

    configs = [
        ("No filter (baseline)", None),
        ("Block R0 (quiet)", {0}),
        ("Block R2 (volatile)", {2}),
        ("Block R0+R2", {0, 2}),
        ("Only R1 (trending)", {0, 2}),
    ]

    for label, blocked in configs:
        gated = combined.copy()
        if blocked:
            for r in blocked:
                gated[regime == r] = 0

        r = run_backtest(df, gated, leverage=1)
        yb = yearly_breakdown(r)

        years_str = "  ".join(
            f"{int(row['year'])}:{row['return_pct']:>+6.1f}%"
            for _, row in yb.iterrows()
        )
        print(f"\n  {label}:")
        print(f"    Total: {r.total_return_pct:>+8.1f}%  Sharpe: {r.sharpe:.2f}"
              f"  MaxDD: {r.max_drawdown_pct:.1f}%  Trades: {r.num_trades}")
        print(f"    {years_str}")


if __name__ == "__main__":
    main()
