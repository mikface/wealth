#!/usr/bin/env python3
"""Test macro trend filter: slow 4h EMA gates long/short entries."""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.indicators.technical import ema
from src.backtest.engine import run_dual_backtest, yearly_breakdown


def build_macro_filtered_positions(
    df_5m, df_4h, long_params, short_params, macro_ema_period,
):
    """Build dual-stream positions gated by macro 4h trend."""

    # Compute macro EMA on 4h
    df_4h = df_4h.copy()
    df_4h["macro_ema"] = ema(df_4h["close"], macro_ema_period)

    # Macro trend: above = bullish, below = bearish
    df_4h["macro_bull"] = (df_4h["close"] > df_4h["macro_ema"]).astype(int)
    df_4h["macro_bear"] = (df_4h["close"] < df_4h["macro_ema"]).astype(int)

    # Align to 5m (with 4h lookahead prevention)
    macro_df = df_4h[["macro_bull", "macro_bear"]].copy()
    macro_df.index = macro_df.index + pd.Timedelta(hours=4)
    if df_5m.index.dtype != macro_df.index.dtype:
        macro_df.index = macro_df.index.as_unit(df_5m.index.unit)

    df_5m_aligned = pd.merge_asof(
        df_5m[["close"]], macro_df,
        left_index=True, right_index=True, direction="backward",
    )
    macro_bull = df_5m_aligned["macro_bull"].fillna(0).values.astype(bool)
    macro_bear = df_5m_aligned["macro_bear"].fillna(0).values.astype(bool)

    # Build ScalpV2 signals
    long_strat = ScalpV2(params=long_params)
    df_long = long_strat.prepare_data(df_5m, df_4h)
    el, xl, _, _ = long_strat.generate_signals(df_long)

    short_strat = ScalpV2(params=short_params)
    df_short = short_strat.prepare_data(df_5m, df_4h)
    _, _, es, xs = short_strat.generate_signals(df_short)

    valid = df_long["adx_4h"].notna() & df_long["rsi"].notna() & df_short["rsi"].notna()
    df_out = df_long[valid].copy()
    el, xl = el[valid], xl[valid]
    es, xs = es[valid], xs[valid]
    mb = macro_bull[valid]
    mbear = macro_bear[valid]

    # Gate entries by macro trend
    # Longs only in macro uptrend, shorts only in macro downtrend
    el_gated = el & pd.Series(mb, index=el.index)
    es_gated = es & pd.Series(mbear, index=es.index)

    # Build independently
    long_pos = build_positions(
        el_gated.values, xl.values,
        np.zeros(len(el), dtype=bool), np.zeros(len(el), dtype=bool),
    )
    short_pos = build_positions(
        np.zeros(len(es), dtype=bool), np.zeros(len(es), dtype=bool),
        es_gated.values, xs.values,
    )

    return df_out, long_pos, short_pos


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

    # Test different macro EMA periods
    periods = [50, 75, 100, 150, 200]

    print(f"\n{'='*75}")
    print(f"  Macro Trend Filter Test (4h EMA) — ScalpV2 Dual-Stream 5m")
    print(f"{'='*75}")

    # Baseline: no macro filter
    from scripts.run_combined import build_long_short_positions
    df_base, lp, sp = build_long_short_positions(df_5m, df_4h, long_params, short_params)
    r_base = run_dual_backtest(df_base, lp, sp, leverage=1)
    yb_base = yearly_breakdown(r_base)

    print(f"\n  Baseline (no macro filter):")
    print(f"    Total: {r_base.total_return_pct:>+8.1f}%  Sharpe: {r_base.sharpe:.2f}"
          f"  MaxDD: {r_base.max_drawdown_pct:.1f}%  Trades: {r_base.num_trades}")
    years_str = "  ".join(
        f"{int(row['year'])}:{row['return_pct']:>+6.1f}%"
        for _, row in yb_base.iterrows()
    )
    print(f"    {years_str}")

    for period in periods:
        df, lp, sp = build_macro_filtered_positions(
            df_5m, df_4h, long_params, short_params, period,
        )
        r = run_dual_backtest(df, lp, sp, leverage=1)
        yb = yearly_breakdown(r)

        n_long = (lp == 1).sum()
        n_short = (sp == -1).sum()

        print(f"\n  Macro EMA({period}) filter (4h ≈ {period*4/24:.0f} days):")
        print(f"    Total: {r.total_return_pct:>+8.1f}%  Sharpe: {r.sharpe:.2f}"
              f"  MaxDD: {r.max_drawdown_pct:.1f}%  Trades: {r.num_trades}"
              f"  (L={n_long:,} S={n_short:,} bars)")
        years_str = "  ".join(
            f"{int(row['year'])}:{row['return_pct']:>+6.1f}%"
            for _, row in yb.iterrows()
        )
        print(f"    {years_str}")


if __name__ == "__main__":
    main()
