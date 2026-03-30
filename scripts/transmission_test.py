#!/usr/bin/env python3
"""Transmission system: Yellow Light + Regime-Dependent Signal Asymmetry.

Green:  price > EMA50 > EMA200  → base +50%, all signals allowed
Yellow: price > EMA50, < EMA200 → base 0%, longs need stricter confluence
Red:    price < EMA50 < EMA200  → base -25%, longs BLOCKED, shorts aggressive
Amber:  price < EMA50, > EMA200 → base +25%, shorts blocked (pullback in bull)
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.indicators.technical import ema
from src.backtest.engine import run_backtest, yearly_breakdown


def build_4state_regime(df_4h, df_entry, fast_period=50, slow_period=200):
    """Build 4-state macro regime aligned to entry timeframe.

    Returns array of regime codes:
      3 = Green  (price > fast > slow) — full bull
      2 = Amber  (price < fast, price > slow) — bull pullback
      1 = Yellow (price > fast, price < slow) — bear recovery
      0 = Red    (price < fast < slow) — full bear
    """
    df_4h = df_4h.copy()
    df_4h["ema_fast"] = ema(df_4h["close"], fast_period)
    df_4h["ema_slow"] = ema(df_4h["close"], slow_period)

    green = (df_4h["close"] > df_4h["ema_fast"]) & (df_4h["ema_fast"] > df_4h["ema_slow"])
    amber = (df_4h["close"] < df_4h["ema_fast"]) & (df_4h["close"] > df_4h["ema_slow"])
    yellow = (df_4h["close"] > df_4h["ema_fast"]) & (df_4h["close"] < df_4h["ema_slow"])
    red = (df_4h["close"] < df_4h["ema_fast"]) & (df_4h["ema_fast"] < df_4h["ema_slow"])

    regime = pd.Series(0, index=df_4h.index, dtype=int)
    regime[yellow] = 1
    regime[amber] = 2
    regime[green] = 3

    # Align to entry TF with lookahead prevention
    regime_df = regime.to_frame("regime")
    regime_df.index = regime_df.index + pd.Timedelta(hours=4)
    if df_entry.index.dtype != regime_df.index.dtype:
        regime_df.index = regime_df.index.as_unit(df_entry.index.unit)

    aligned = pd.merge_asof(
        df_entry[["close"]], regime_df,
        left_index=True, right_index=True, direction="backward",
    )
    return aligned["regime"].fillna(0).astype(int).values


def build_transmission_positions(
    df_5m, df_4h,
    long_params, short_params,
    strict_long_params,
    fast_period=50, slow_period=200,
    green_base=0.50, amber_base=0.25, yellow_base=0.0, red_base=-0.25,
    block_longs_in_red=True,
    strict_longs_in_yellow=True,
    block_shorts_in_green=False,
):
    """Build positions with 4-state regime transmission."""
    regime = build_4state_regime(df_4h, df_5m, fast_period, slow_period)

    # Normal ScalpV2 signals
    long_strat = ScalpV2(params=long_params)
    df_long = long_strat.prepare_data(df_5m, df_4h)
    el, xl, _, _ = long_strat.generate_signals(df_long)

    short_strat = ScalpV2(params=short_params)
    df_short = short_strat.prepare_data(df_5m, df_4h)
    _, _, es, xs = short_strat.generate_signals(df_short)

    # Strict long signals (higher confluence for yellow/transition)
    strict_long_strat = ScalpV2(params=strict_long_params)
    df_strict = strict_long_strat.prepare_data(df_5m, df_4h)
    el_strict, xl_strict, _, _ = strict_long_strat.generate_signals(df_strict)

    valid = df_long["adx_4h"].notna() & df_long["rsi"].notna() & df_short["rsi"].notna()
    df = df_long[valid].copy()
    el, xl = el[valid].values, xl[valid].values
    es, xs = es[valid].values, xs[valid].values
    el_s, xl_s = el_strict[valid].values, xl_strict[valid].values
    reg = regime[valid]

    # Apply regime-dependent signal gating
    el_gated = el.copy()
    es_gated = es.copy()

    if block_longs_in_red:
        el_gated[reg == 0] = False  # No longs in Red

    if strict_longs_in_yellow:
        # In Yellow: only allow strict (high confluence) longs
        yellow_mask = (reg == 1)
        el_gated[yellow_mask] = el_s[yellow_mask]

    if block_shorts_in_green:
        es_gated[reg == 3] = False  # No shorts in Green

    # Build positions
    long_pos = build_positions(
        el_gated, xl,
        np.zeros(len(el), dtype=bool), np.zeros(len(el), dtype=bool),
    )
    short_pos = build_positions(
        np.zeros(len(es), dtype=bool), np.zeros(len(es), dtype=bool),
        es_gated, xs,
    )

    signal_pos = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)
    is_flat = (signal_pos == 0)

    # Apply regime-dependent baseline
    base_map = {0: red_base, 1: yellow_base, 2: amber_base, 3: green_base}
    baseline = np.array([base_map[r] for r in reg])
    positions = signal_pos.copy()
    positions[is_flat] = baseline[is_flat]

    df["regime"] = reg
    return df, positions, long_pos, short_pos, reg


def hodl_yearly(df):
    rows = []
    for year in sorted(df.index.year.unique()):
        yr = df[df.index.year == year]
        ret = (yr["close"].iloc[-1] / yr["close"].iloc[0] - 1) * 100
        rows.append({"year": year, "return_pct": ret})
    return pd.DataFrame(rows)


def fmt_yearly(r, h_yb):
    yb = yearly_breakdown(r)
    parts = []
    for _, row in yb.iterrows():
        yr = int(row["year"])
        s = row["return_pct"]
        hrow = h_yb[h_yb["year"] == yr]
        h = hrow.iloc[0]["return_pct"] if len(hrow) > 0 else 0
        w = "*" if s > h else " "
        parts.append(f"{yr}:{s:>+6.1f}%{w}")
    return "  ".join(parts)


def main():
    print("Loading data...")
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")

    h_ret = (df_5m["close"].iloc[-1] / df_5m["close"].iloc[0] - 1) * 100
    h_yb = hodl_yearly(df_5m)

    long_params = ScalpV2Params(
        ema_pullback=63, rsi_period=28, rsi_threshold=30,
        ema_fast=63, ema_slow=300, confluence_threshold=6,
    )
    short_params = ScalpV2Params(
        ema_pullback=100, rsi_period=32, rsi_threshold=25,
        ema_fast=20, ema_slow=100, confluence_threshold=8,
    )
    # Strict longs: higher confluence required
    strict_long_params = ScalpV2Params(
        ema_pullback=63, rsi_period=28, rsi_threshold=25,  # stricter RSI
        ema_fast=63, ema_slow=300, confluence_threshold=8,  # higher confluence
    )

    print(f"  HODL: {h_ret:+,.1f}%\n")

    # ── Show regime distribution per year ─────────────────────
    regime = build_4state_regime(df_4h, df_5m, 50, 200)
    valid_mask = pd.Series(True, index=df_5m.index)  # approximate
    labels = {0: "Red", 1: "Yellow", 2: "Amber", 3: "Green"}

    print(f"  4-State Regime Distribution (4h EMA 50/200):")
    print(f"  {'Year':<6} {'Green':>7} {'Amber':>7} {'Yellow':>8} {'Red':>7}")
    print(f"  {'─'*6} {'─'*7} {'─'*7} {'─'*8} {'─'*7}")
    for year in sorted(df_5m.index.year.unique()):
        yr_mask = df_5m.index.year == year
        yr_reg = regime[yr_mask]
        total = len(yr_reg)
        print(f"  {year:<6} {(yr_reg==3).sum()/total*100:>6.1f}% {(yr_reg==2).sum()/total*100:>6.1f}%"
              f" {(yr_reg==1).sum()/total*100:>7.1f}% {(yr_reg==0).sum()/total*100:>6.1f}%")

    # ── Test configurations ──────────────────────────────────
    print(f"\n{'='*90}")
    print(f"  Transmission System Tests  (* = beats HODL for that year)")
    print(f"{'='*90}")

    configs = [
        # (label, block_longs_red, strict_longs_yellow, block_shorts_green, fast, green, amber, yellow, red)
        ("A: Previous best (EMA200 only, 50/-25)",
         False, False, False, 200, 0.50, 0.50, -0.25, -0.25),
        ("B: 4-state baseline only (no signal gating)",
         False, False, False, 50, 0.50, 0.25, 0.0, -0.25),
        ("C: 4-state + block longs in Red",
         True, False, False, 50, 0.50, 0.25, 0.0, -0.25),
        ("D: 4-state + block longs Red + strict Yellow",
         True, True, False, 50, 0.50, 0.25, 0.0, -0.25),
        ("E: Full transmission (D + block shorts Green)",
         True, True, True, 50, 0.50, 0.25, 0.0, -0.25),
        ("F: Aggressive bear hedge (Red base -50%)",
         True, True, False, 50, 0.50, 0.25, 0.0, -0.50),
        ("G: Conservative (no short hedge)",
         True, True, False, 50, 0.50, 0.25, 0.0, 0.0),
        ("H: Fast macro (EMA 30/150)",
         True, True, False, 30, 0.50, 0.25, 0.0, -0.25),
    ]

    best = None
    best_score = -999

    for label, blr, sly, bsg, fast, gb, ab, yb_val, rb in configs:
        slow = 200 if fast != 30 else 150

        df, pos, lp, sp, reg = build_transmission_positions(
            df_5m, df_4h, long_params, short_params, strict_long_params,
            fast_period=fast, slow_period=slow,
            green_base=gb, amber_base=ab, yellow_base=yb_val, red_base=rb,
            block_longs_in_red=blr, strict_longs_in_yellow=sly,
            block_shorts_in_green=bsg,
        )
        r = run_backtest(df, pos, leverage=1)
        yb = yearly_breakdown(r)
        min_yr = yb["return_pct"].min()

        beats = "BEATS" if r.total_return_pct > h_ret else ""
        score = r.sharpe
        if score > best_score:
            best_score = score
            best = (label, r, pos, df, reg)

        print(f"\n  {label}:")
        print(f"    {r.total_return_pct:>+8.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}%  Trades={r.num_trades}  {beats}")
        print(f"    {fmt_yearly(r, h_yb)}")

    # Show best in detail
    label, r_best, pos_best, df_best, reg_best = best
    yb_best = yearly_breakdown(r_best)

    print(f"\n{'='*90}")
    print(f"  BEST: {label}")
    print(f"{'='*90}")
    print(f"  Strategy: {r_best.total_return_pct:+,.1f}%  Sharpe: {r_best.sharpe:.2f}  MaxDD: {r_best.max_drawdown_pct:.1f}%")
    print(f"  HODL:     {h_ret:+,.1f}%  Sharpe: 0.27  MaxDD: -77.4%")
    print(f"  Alpha:    {r_best.total_return_pct - h_ret:+,.1f}%  ({r_best.total_return_pct/h_ret:.1f}x HODL)")

    print(f"\n  {'Year':<6} {'Strat':>9} {'HODL':>9} {'Δ':>8} {'MaxDD':>8} {'Win':>8}")
    print(f"  {'─'*6} {'─'*9} {'─'*9} {'─'*8} {'─'*8} {'─'*8}")
    for _, row in yb_best.iterrows():
        yr = int(row["year"])
        s_ret = row["return_pct"]
        hrow = h_yb[h_yb["year"] == yr]
        h_r = hrow.iloc[0]["return_pct"] if len(hrow) > 0 else 0
        delta = s_ret - h_r
        winner = "STRAT" if s_ret > h_r else "HODL"
        print(f"  {yr:<6} {s_ret:>+8.1f}% {h_r:>+8.1f}% {delta:>+7.1f}% {row['max_dd_pct']:>7.1f}% {winner:>8}")

    # Leverage
    print(f"\n  Leverage:")
    for lev in [1, 2, 3]:
        r = run_backtest(df_best, pos_best, leverage=lev)
        beats = "BEATS" if r.total_return_pct > h_ret else ""
        yb_l = yearly_breakdown(r)
        years_str = "  ".join(f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb_l.iterrows())
        print(f"    {lev}x: {r.total_return_pct:>+10,.1f}%  DD={r.max_drawdown_pct:.1f}%  Sh={r.sharpe:.2f}  {beats}")
        print(f"       {years_str}")

    print()


if __name__ == "__main__":
    main()
