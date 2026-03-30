#!/usr/bin/env python3
"""Full allocation strategy: 100% capital per trade direction, no 50/50 split."""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.backtest.engine import run_backtest, yearly_breakdown


def hodl_yearly(df):
    """Compute HODL yearly returns and drawdowns."""
    rows = []
    for year in sorted(df.index.year.unique()):
        yr = df[df.index.year == year]
        ret = (yr["close"].iloc[-1] / yr["close"].iloc[0] - 1) * 100
        peak = yr["close"].cummax()
        dd = ((yr["close"] - peak) / peak).min() * 100
        rows.append({"year": year, "return_pct": ret, "max_dd_pct": dd})
    return pd.DataFrame(rows)


def hodl_total(df):
    ret = (df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100
    peak = df["close"].cummax()
    dd = ((df["close"] - peak) / peak).min() * 100
    # Sharpe of HODL
    log_ret = np.log(df["close"] / df["close"].shift(1)).dropna()
    ppy = int(365.25 * 24 * 3600 / df.index.to_series().diff().median().total_seconds())
    sharpe = float(log_ret.mean() / log_ret.std() * np.sqrt(ppy)) if log_ret.std() > 0 else 0
    return ret, dd, sharpe


def main():
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")

    hodl_ret, hodl_dd, hodl_sharpe = hodl_total(df_5m)
    hodl_yb = hodl_yearly(df_5m)

    long_params = ScalpV2Params(
        ema_pullback=63, rsi_period=28, rsi_threshold=30,
        ema_fast=63, ema_slow=300, confluence_threshold=6,
    )
    short_params = ScalpV2Params(
        ema_pullback=100, rsi_period=32, rsi_threshold=25,
        ema_fast=20, ema_slow=100, confluence_threshold=8,
    )

    # Build positions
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

    # Combined: when long, full long. When short, full short. No 50/50.
    # If both long and short are active at same bar, long wins (rare).
    combined = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)

    # Exposure stats
    pct_long = (combined > 0).mean() * 100
    pct_short = (combined < 0).mean() * 100
    pct_flat = (combined == 0).mean() * 100

    print(f"{'='*75}")
    print(f"  Full Allocation Strategy vs HODL — BTCUSDT 5m (2021-2026)")
    print(f"{'='*75}")
    print(f"\n  Exposure: {pct_long:.0f}% long, {pct_short:.0f}% short, {pct_flat:.0f}% flat")
    print(f"  HODL: {hodl_ret:+,.1f}% return, {hodl_dd:.1f}% max DD, Sharpe {hodl_sharpe:.2f}")

    # Full allocation configs
    configs = [
        ("Long-only (100% alloc)", long_pos.astype(np.float64)),
        ("Short-only (100% alloc)", short_pos.astype(np.float64)),
        ("Combined L+S (full alloc)", combined),
    ]

    print(f"\n  {'Config':<30} {'Total':>8} {'Sharpe':>7} {'MaxDD':>7} {'Trades':>7}")
    print(f"  {'─'*30} {'─'*8} {'─'*7} {'─'*7} {'─'*7}")
    print(f"  {'HODL':<30} {hodl_ret:>+7.1f}% {hodl_sharpe:>6.2f}  {hodl_dd:>6.1f}%     n/a")

    results = {}
    for label, pos in configs:
        r = run_backtest(df, pos, leverage=1)
        results[label] = r
        print(f"  {label:<30} {r.total_return_pct:>+7.1f}% {r.sharpe:>6.2f}  {r.max_drawdown_pct:>6.1f}% {r.num_trades:>7}")

    # Yearly comparison
    print(f"\n  Yearly: HODL vs Combined (full alloc)")
    print(f"  {'Year':<6} {'HODL':>9} {'HDD':>7} {'Strat':>9} {'SDD':>7} {'Δ':>7}")
    print(f"  {'─'*6} {'─'*9} {'─'*7} {'─'*9} {'─'*7} {'─'*7}")

    r_comb = results["Combined L+S (full alloc)"]
    yb_strat = yearly_breakdown(r_comb)

    for _, hrow in hodl_yb.iterrows():
        yr = int(hrow["year"])
        h_ret = hrow["return_pct"]
        h_dd = hrow["max_dd_pct"]
        srow = yb_strat[yb_strat["year"] == yr]
        if len(srow) > 0:
            s_ret = srow.iloc[0]["return_pct"]
            s_dd = srow.iloc[0]["max_dd_pct"]
            delta = s_ret - h_ret
            print(f"  {yr:<6} {h_ret:>+8.1f}% {h_dd:>6.1f}% {s_ret:>+8.1f}% {s_dd:>6.1f}% {delta:>+6.1f}%")

    # Now test leverage
    print(f"\n  {'='*75}")
    print(f"  Leverage Scaling — Combined full alloc vs HODL ({hodl_ret:+,.1f}%)")
    print(f"  {'='*75}")
    print(f"\n  {'Lev':>4} {'Return':>10} {'MaxDD':>8} {'Sharpe':>8} {'vs HODL':>9}")
    print(f"  {'─'*4} {'─'*10} {'─'*8} {'─'*8} {'─'*9}")
    for lev in [1, 2, 3]:
        r = run_backtest(df, combined, leverage=lev)
        beats = "BEATS" if r.total_return_pct > hodl_ret else "loses"
        print(f"  {lev:>3}x {r.total_return_pct:>+9.1f}% {r.max_drawdown_pct:>7.1f}% {r.sharpe:>8.2f}  {beats}")
        yb = yearly_breakdown(r)
        years_str = "  ".join(f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb.iterrows())
        print(f"       {years_str}")


if __name__ == "__main__":
    main()
