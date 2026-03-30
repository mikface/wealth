#!/usr/bin/env python3
"""Dynamic baseline: 50% HODL in bull macro, 0% in bear macro."""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.indicators.technical import ema
from src.backtest.engine import run_backtest, yearly_breakdown


def hodl_metrics(df):
    ret = (df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100
    peak = df["close"].cummax()
    dd = ((df["close"] - peak) / peak).min() * 100
    log_ret = np.log(df["close"] / df["close"].shift(1)).dropna()
    ppy = int(365.25 * 24 * 3600 / df.index.to_series().diff().median().total_seconds())
    sharpe = float(log_ret.mean() / log_ret.std() * np.sqrt(ppy))
    return ret, dd, sharpe


def hodl_yearly(df):
    rows = []
    for year in sorted(df.index.year.unique()):
        yr = df[df.index.year == year]
        ret = (yr["close"].iloc[-1] / yr["close"].iloc[0] - 1) * 100
        peak = yr["close"].cummax()
        dd = ((yr["close"] - peak) / peak).min() * 100
        rows.append({"year": year, "return_pct": ret, "max_dd_pct": dd})
    return pd.DataFrame(rows)


def build_macro_aligned(df_4h, df_entry, ema_period):
    """Align 4h macro EMA to entry timeframe with lookahead prevention."""
    df_4h = df_4h.copy()
    df_4h["macro_ema"] = ema(df_4h["close"], ema_period)
    df_4h["macro_bull"] = (df_4h["close"] > df_4h["macro_ema"]).astype(float)

    macro_df = df_4h[["macro_bull"]].copy()
    macro_df.index = macro_df.index + pd.Timedelta(hours=4)
    if df_entry.index.dtype != macro_df.index.dtype:
        macro_df.index = macro_df.index.as_unit(df_entry.index.unit)

    aligned = pd.merge_asof(
        df_entry[["close"]], macro_df,
        left_index=True, right_index=True, direction="backward",
    )
    return aligned["macro_bull"].fillna(0).values


def main():
    print("Loading data...")
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")

    h_ret, h_dd, h_sharpe = hodl_metrics(df_5m)
    h_yb = hodl_yearly(df_5m)

    long_params = ScalpV2Params(
        ema_pullback=63, rsi_period=28, rsi_threshold=30,
        ema_fast=63, ema_slow=300, confluence_threshold=6,
    )
    short_params = ScalpV2Params(
        ema_pullback=100, rsi_period=32, rsi_threshold=25,
        ema_fast=20, ema_slow=100, confluence_threshold=8,
    )

    # Build ScalpV2 signals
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

    # Base combined (signal takes priority)
    signal_pos = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)
    is_flat = (signal_pos == 0)

    print(f"\n{'='*80}")
    print(f"  Dynamic Baseline Test — BTCUSDT 5m")
    print(f"  HODL: {h_ret:+,.1f}%  MaxDD: {h_dd:.1f}%  Sharpe: {h_sharpe:.2f}")
    print(f"{'='*80}")

    # Test: fixed baseline variants first
    print(f"\n  Fixed baseline (no macro filter):")
    for baseline in [0.0, 0.25, 0.5, 0.75, 1.0]:
        pos = signal_pos.copy()
        pos[is_flat] = baseline
        r = run_backtest(df, pos, leverage=1)
        yb = yearly_breakdown(r)
        years_str = "  ".join(f"{int(row['year'])}:{row['return_pct']:>+5.0f}%" for _, row in yb.iterrows())
        beats = "BEATS" if r.total_return_pct > h_ret else ""
        print(f"    Base={baseline:.0%}: {r.total_return_pct:>+8.1f}% Sh={r.sharpe:.2f} DD={r.max_drawdown_pct:.1f}% {beats}")
        print(f"           {years_str}")

    # Test: dynamic baseline with macro filter
    # 4h EMA periods to test (equivalent daily periods in parentheses)
    # 4h has 6 bars/day, so EMA(200) on 4h ≈ EMA(33) on daily
    # For ~200 DMA equivalent: 200 * 6 = 1200 on 4h, but that's very slow
    # More practical: test 100-300 on 4h (≈17-50 day MA)

    print(f"\n  Dynamic baseline: bull→50%, bear→0%")
    print(f"  (Macro: 4h EMA, bull = close > EMA)")

    best = None
    best_score = -999

    for macro_p in [50, 100, 150, 200, 300]:
        macro_bull = build_macro_aligned(df_4h, df, macro_p)
        macro_bull_valid = macro_bull[valid] if len(macro_bull) >= len(valid) else macro_bull

        # Dynamic baseline: 50% when bull, 0% when bear
        pos = signal_pos.copy()
        pos[is_flat] = np.where(macro_bull_valid[is_flat] > 0.5, 0.5, 0.0)

        r = run_backtest(df, pos, leverage=1)
        yb = yearly_breakdown(r)
        years_str = "  ".join(f"{int(row['year'])}:{row['return_pct']:>+5.0f}%" for _, row in yb.iterrows())
        min_yr = yb["return_pct"].min()
        beats = "BEATS" if r.total_return_pct > h_ret else ""

        days = macro_p * 4 / 24
        print(f"\n    EMA({macro_p}) ≈ {days:.0f}d: {r.total_return_pct:>+8.1f}% Sh={r.sharpe:.2f} DD={r.max_drawdown_pct:.1f}% MinYr={min_yr:>+.1f}% {beats}")
        print(f"           {years_str}")

        # Score by Sharpe * (1 - abs(min_yr)/100) to penalize bad years
        score = r.sharpe * (1 + min_yr / 100) if min_yr < 0 else r.sharpe
        if score > best_score:
            best_score = score
            best = (macro_p, r, pos)

    # Try more nuanced: bull→50%, neutral→25%, bear→0%
    print(f"\n  Dynamic baseline: bull→50%, bear→0%, with gradual transition")

    for macro_p in [100, 200, 300]:
        macro_bull = build_macro_aligned(df_4h, df, macro_p)
        macro_bull_valid = macro_bull[valid] if len(macro_bull) >= len(valid) else macro_bull

        # Also try: bear baseline = slight short (-0.25) to hedge
        for bear_base, label in [(0.0, "bear=0%"), (-0.25, "bear=-25%")]:
            pos = signal_pos.copy()
            pos[is_flat] = np.where(macro_bull_valid[is_flat] > 0.5, 0.5, bear_base)

            r = run_backtest(df, pos, leverage=1)
            yb = yearly_breakdown(r)
            years_str = "  ".join(f"{int(row['year'])}:{row['return_pct']:>+5.0f}%" for _, row in yb.iterrows())
            min_yr = yb["return_pct"].min()
            beats = "BEATS" if r.total_return_pct > h_ret else ""

            score = r.sharpe * (1 + min_yr / 100) if min_yr < 0 else r.sharpe
            if score > best_score:
                best_score = score
                best = (macro_p, r, pos)

            days = macro_p * 4 / 24
            print(f"\n    EMA({macro_p}) ≈ {days:.0f}d {label}: {r.total_return_pct:>+8.1f}% Sh={r.sharpe:.2f} DD={r.max_drawdown_pct:.1f}% MinYr={min_yr:>+.1f}% {beats}")
            print(f"           {years_str}")

    # Show best config in detail
    macro_p, r_best, pos_best = best
    print(f"\n{'='*80}")
    print(f"  BEST CONFIG: Macro EMA({macro_p})")
    print(f"{'='*80}")
    print(f"  Strategy: {r_best.total_return_pct:+,.1f}%  Sharpe: {r_best.sharpe:.2f}  MaxDD: {r_best.max_drawdown_pct:.1f}%")
    print(f"  HODL:     {h_ret:+,.1f}%  Sharpe: {h_sharpe:.2f}  MaxDD: {h_dd:.1f}%")
    print(f"  Alpha:    {r_best.total_return_pct - h_ret:+,.1f}%  Sharpe: {r_best.sharpe/h_sharpe:.1f}x HODL")

    yb = yearly_breakdown(r_best)
    print(f"\n  {'Year':<6} {'Strat':>9} {'HODL':>9} {'Δ':>8} {'MaxDD':>8} {'Winner':>8}")
    print(f"  {'─'*6} {'─'*9} {'─'*9} {'─'*8} {'─'*8} {'─'*8}")
    strat_wins = 0
    for _, row in yb.iterrows():
        yr = int(row["year"])
        s_ret = row["return_pct"]
        hrow = h_yb[h_yb["year"] == yr]
        h_r = hrow.iloc[0]["return_pct"] if len(hrow) > 0 else 0
        delta = s_ret - h_r
        winner = "STRAT" if s_ret > h_r else "HODL"
        if s_ret > h_r:
            strat_wins += 1
        print(f"  {yr:<6} {s_ret:>+8.1f}% {h_r:>+8.1f}% {delta:>+7.1f}% {row['max_dd_pct']:>7.1f}% {winner:>8}")

    print(f"\n  Strategy wins {strat_wins}/{len(yb)} years")

    # Leverage scaling
    print(f"\n  Leverage scaling:")
    for lev in [1, 2, 3]:
        r = run_backtest(df, pos_best, leverage=lev)
        yb_l = yearly_breakdown(r)
        years_str = "  ".join(f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb_l.iterrows())
        beats = "BEATS" if r.total_return_pct > h_ret else "loses"
        print(f"    {lev}x: {r.total_return_pct:>+10,.1f}%  DD={r.max_drawdown_pct:.1f}%  Sh={r.sharpe:.2f}  {beats}")
        print(f"       {years_str}")

    print()


if __name__ == "__main__":
    main()
