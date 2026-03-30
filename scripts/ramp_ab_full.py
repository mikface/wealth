#!/usr/bin/env python3
"""Run Ramp(1m,25%) + AB(8%) on full data range (2019-2026)."""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.indicators.technical import ema
from src.backtest.engine import run_backtest, yearly_breakdown


LONG_PARAMS = ScalpV2Params(
    ema_pullback=63, rsi_period=28, rsi_threshold=30,
    ema_fast=63, ema_slow=300, confluence_threshold=6,
)
SHORT_PARAMS = ScalpV2Params(
    ema_pullback=100, rsi_period=32, rsi_threshold=25,
    ema_fast=20, ema_slow=100, confluence_threshold=8,
)

MACRO_EMA_PERIOD = 200
BULL_BASELINE = 0.50
BEAR_BASELINE = -0.25


def build_ensemble_positions(df_5m, df_4h):
    """Production ensemble: ScalpV2 + Dynamic Baseline."""
    long_strat = ScalpV2(params=LONG_PARAMS)
    df_long = long_strat.prepare_data(df_5m, df_4h)
    el, xl, _, _ = long_strat.generate_signals(df_long)

    short_strat = ScalpV2(params=SHORT_PARAMS)
    df_short = short_strat.prepare_data(df_5m, df_4h)
    _, _, es, xs = short_strat.generate_signals(df_short)

    valid = df_long["adx_4h"].notna() & df_long["rsi"].notna() & df_short["rsi"].notna()
    df = df_long[valid].copy()
    el, xl = el[valid].values, xl[valid].values
    es, xs = es[valid].values, xs[valid].values

    long_pos = build_positions(el, xl, np.zeros(len(el), dtype=bool), np.zeros(len(el), dtype=bool))
    short_pos = build_positions(np.zeros(len(es), dtype=bool), np.zeros(len(es), dtype=bool), es, xs)

    # Signal-based positions (full allocation)
    signal_pos = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)
    is_flat = signal_pos == 0

    # Macro trend
    df_4h_c = df_4h.copy()
    df_4h_c["macro_ema"] = ema(df_4h_c["close"], MACRO_EMA_PERIOD)
    df_4h_c["macro_bull"] = (df_4h_c["close"] > df_4h_c["macro_ema"]).astype(float)

    macro_df = df_4h_c[["macro_bull"]].copy()
    macro_df.index = macro_df.index + pd.Timedelta(hours=4)
    if df.index.dtype != macro_df.index.dtype:
        macro_df.index = macro_df.index.as_unit(df.index.unit)

    aligned = pd.merge_asof(
        df[["close"]], macro_df,
        left_index=True, right_index=True, direction="backward",
    )
    macro_bull = aligned["macro_bull"].fillna(0).values

    # Dynamic baseline
    positions = signal_pos.copy()
    positions[is_flat] = np.where(macro_bull[is_flat] > 0.5, BULL_BASELINE, BEAR_BASELINE)

    return df, positions


def apply_monthly_rampup(df, positions, ramp_months=1, start_scale=0.25):
    """Start each year at reduced exposure, ramp up over ramp_months."""
    months = df.index.month.values
    years = df.index.year.values
    filtered = positions.copy()

    current_year = years[0]
    start_month = months[0]

    for i in range(len(filtered)):
        if years[i] != current_year:
            current_year = years[i]
            start_month = months[i]

        months_in = months[i] - start_month
        if months_in < 0:
            months_in += 12

        if months_in < ramp_months:
            scale = start_scale + (1.0 - start_scale) * (months_in / ramp_months)
            filtered[i] = positions[i] * scale

    return filtered


def apply_annual_budget(df, positions, max_loss=0.08, residual=0.05):
    """Annual loss budget: trip at max_loss, reduce to residual for rest of year."""
    price_ret = df["close"].pct_change().fillna(0).values
    n = len(positions)
    filtered = positions.copy()
    years = df.index.year.values

    annual_equity = 1.0
    current_year = years[0]
    budget_blown = False

    for i in range(1, n):
        if years[i] != current_year:
            current_year = years[i]
            annual_equity = 1.0
            budget_blown = False

        if budget_blown:
            filtered[i] = positions[i] * residual
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)
        else:
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)
            if (1 - annual_equity) >= max_loss:
                budget_blown = True
                filtered[i] = positions[i] * residual

    return filtered


def hodl_yearly(df):
    rows = []
    for year in sorted(df.index.year.unique()):
        yr = df[df.index.year == year]
        ret = (yr["close"].iloc[-1] / yr["close"].iloc[0] - 1) * 100
        rows.append({"year": year, "return_pct": ret})
    return pd.DataFrame(rows)


def main():
    print("Loading data...")
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")
    print(f"  5m: {len(df_5m):,} bars  ({df_5m.index[0]} to {df_5m.index[-1]})")
    print(f"  4h: {len(df_4h):,} bars  ({df_4h.index[0]} to {df_4h.index[-1]})")

    h_ret = (df_5m["close"].iloc[-1] / df_5m["close"].iloc[0] - 1) * 100
    h_yb = hodl_yearly(df_5m)

    # Build base ensemble
    print("\nBuilding ensemble positions...")
    df, base_positions = build_ensemble_positions(df_5m, df_4h)
    print(f"  Strategy bars: {len(df):,} ({df.index[0]} to {df.index[-1]})")

    # Apply Ramp + AB
    ramp_pos = apply_monthly_rampup(df, base_positions, ramp_months=1, start_scale=0.25)
    positions = apply_annual_budget(df, ramp_pos, max_loss=0.08, residual=0.05)

    # Run backtests
    r = run_backtest(df, positions, leverage=1)
    r_base = run_backtest(df, base_positions, leverage=1)

    print(f"\n{'='*80}")
    print(f"  Ramp(1m,25%) + AB(8%) — BTC/USDT 5m ({df.index[0].year}-{df.index[-1].year})")
    print(f"{'='*80}")

    print(f"\n  ── Overall ──")
    print(f"  {'Metric':<20} {'Ramp+AB':>12} {'Base Ensemble':>14} {'HODL':>10}")
    print(f"  {'─'*20} {'─'*12} {'─'*14} {'─'*10}")
    print(f"  {'Total Return':<20} {r.total_return_pct:>+11.1f}% {r_base.total_return_pct:>+13.1f}% {h_ret:>+9.1f}%")
    print(f"  {'Sharpe Ratio':<20} {r.sharpe:>12.2f} {r_base.sharpe:>14.2f}")
    print(f"  {'Max Drawdown':<20} {r.max_drawdown_pct:>11.1f}% {r_base.max_drawdown_pct:>13.1f}%")
    print(f"  {'Win Rate':<20} {r.win_rate:>11.1f}% {r_base.win_rate:>13.1f}%")
    print(f"  {'Profit Factor':<20} {r.profit_factor:>12.2f} {r_base.profit_factor:>14.2f}")
    print(f"  {'Total Trades':<20} {r.num_trades:>12,} {r_base.num_trades:>14,}")

    # Yearly breakdown
    yb = yearly_breakdown(r)
    yb_base = yearly_breakdown(r_base)

    print(f"\n  ── Year by Year ──")
    print(f"  {'Year':<6} {'Ramp+AB':>10} {'Base':>10} {'HODL':>10} {'vs HODL':>9} {'Trades':>7} {'WR':>6}")
    print(f"  {'─'*6} {'─'*10} {'─'*10} {'─'*10} {'─'*9} {'─'*7} {'─'*6}")

    strat_wins = 0
    for _, row in yb.iterrows():
        yr = int(row["year"])
        s_ret = row["return_pct"]

        # Base
        brow = yb_base[yb_base["year"] == yr]
        b_ret = brow.iloc[0]["return_pct"] if len(brow) > 0 else 0

        # HODL
        hrow = h_yb[h_yb["year"] == yr]
        h_r = hrow.iloc[0]["return_pct"] if len(hrow) > 0 else 0

        delta = s_ret - h_r
        winner = "*" if s_ret > h_r else " "
        if s_ret > h_r:
            strat_wins += 1

        print(f"  {yr:<6} {s_ret:>+9.1f}% {b_ret:>+9.1f}% {h_r:>+9.1f}% {delta:>+8.1f}%{winner}"
              f" {int(row['trades']):>6} {row['win_rate']:>5.1f}%")

    print(f"\n  Strategy wins {strat_wins}/{len(yb)} years vs HODL")

    # Exposure analysis
    print(f"\n  ── Exposure Analysis ──")
    for year in sorted(df.index.year.unique()):
        yr_mask = df.index.year == year
        yr_pos = positions[yr_mask]
        pct_long = (yr_pos > 0.01).mean() * 100
        pct_short = (yr_pos < -0.01).mean() * 100
        pct_flat = ((yr_pos >= -0.01) & (yr_pos <= 0.01)).mean() * 100
        avg_size = np.abs(yr_pos).mean()
        print(f"  {year}: long={pct_long:.0f}%  short={pct_short:.0f}%  flat={pct_flat:.0f}%  avg|pos|={avg_size:.2f}")

    # Leverage scaling
    print(f"\n  ── Leverage Scaling ──")
    print(f"  {'Lev':>4} {'Return':>12} {'MaxDD':>9} {'Sharpe':>8}")
    print(f"  {'─'*4} {'─'*12} {'─'*9} {'─'*8}")
    for lev in [1, 2, 3, 5]:
        rl = run_backtest(df, positions, leverage=lev)
        print(f"  {lev:>3}x {rl.total_return_pct:>+11,.1f}% {rl.max_drawdown_pct:>8.1f}% {rl.sharpe:>8.2f}")

    print()


if __name__ == "__main__":
    main()
