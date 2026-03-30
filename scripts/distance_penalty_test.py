#!/usr/bin/env python3
"""Test Distance from Mean penalty to reduce 2022 losses.

Hypothesis: When price is far below EMA200, ScalpV2 long entries are
counter-trend and have negative expected value. Instead of binary gating
(which kills 2025), apply a graduated size penalty:

  distance = (EMA200 - price) / EMA200  (positive when below)
  penalty = clip(distance / threshold, 0, max_penalty)
  long_size = 1.0 - penalty

This scales down long allocation smoothly as price moves further below
the mean, without completely blocking entries.

Also tests time-based exit (Asymmetric Trade Lifecycle):
Counter-trend trades (longs in bear) get a maximum holding period.
If not profitable within N bars, force exit to prevent death by
a thousand cuts.
"""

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


def build_macro_distance(df_4h, df_entry, ema_period=200):
    """Compute distance-from-mean aligned to entry timeframe.

    Returns:
        distance: positive when price below EMA, negative when above
        macro_bull: 1 when above EMA, 0 when below
    """
    df_4h = df_4h.copy()
    df_4h["macro_ema"] = ema(df_4h["close"], ema_period)
    df_4h["distance"] = (df_4h["macro_ema"] - df_4h["close"]) / df_4h["macro_ema"]
    df_4h["macro_bull"] = (df_4h["close"] > df_4h["macro_ema"]).astype(float)

    macro_df = df_4h[["distance", "macro_bull"]].copy()
    macro_df.index = macro_df.index + pd.Timedelta(hours=4)
    if df_entry.index.dtype != macro_df.index.dtype:
        macro_df.index = macro_df.index.as_unit(df_entry.index.unit)

    aligned = pd.merge_asof(
        df_entry[["close"]], macro_df,
        left_index=True, right_index=True, direction="backward",
    )
    distance = aligned["distance"].fillna(0).values
    macro_bull = aligned["macro_bull"].fillna(0).values
    return distance, macro_bull


def build_positions_with_distance_penalty(
    df_5m, df_4h,
    penalty_threshold=0.15,  # start penalty when >15% below EMA
    max_penalty=0.80,        # reduce long size by up to 80%
    penalty_mode="long_only",  # "long_only" or "both"
    time_exit_bars=0,        # 0 = disabled, >0 = force exit counter-trend after N bars
):
    """Build ensemble positions with distance-from-mean penalty.

    Args:
        penalty_threshold: distance (fraction) at which penalty starts
        max_penalty: maximum penalty applied (0.8 = reduce to 20% size)
        penalty_mode: which signals to penalize
        time_exit_bars: max bars for counter-trend trades (0=disabled)
    """
    # Generate ScalpV2 signals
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

    # Get distance from mean
    distance, macro_bull = build_macro_distance(df_4h, df[["close"]], MACRO_EMA_PERIOD)

    # Build raw positions
    long_pos = build_positions(
        el, xl,
        np.zeros(len(el), dtype=bool), np.zeros(len(el), dtype=bool),
    )
    short_pos = build_positions(
        np.zeros(len(es), dtype=bool), np.zeros(len(es), dtype=bool),
        es, xs,
    )

    # Apply time-based exit for counter-trend trades
    if time_exit_bars > 0:
        long_pos = _apply_time_exit(long_pos, macro_bull, time_exit_bars, counter_side="long")
        short_pos = _apply_time_exit(short_pos, macro_bull, time_exit_bars, counter_side="short")

    # Signal positions with full allocation
    signal_pos = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)

    # Apply distance penalty to long signal positions
    if penalty_mode in ("long_only", "both"):
        long_mask = signal_pos > 0
        if np.any(long_mask):
            # penalty ramps linearly from 0 at threshold to max_penalty at 2*threshold
            penalty = np.clip(
                (distance - penalty_threshold) / penalty_threshold * max_penalty,
                0, max_penalty,
            )
            signal_pos[long_mask] = signal_pos[long_mask] * (1 - penalty[long_mask])

    if penalty_mode == "both":
        short_mask = signal_pos < 0
        if np.any(short_mask):
            # For shorts: penalize when price far above EMA (distance negative)
            above_dist = np.clip(-distance, 0, None)
            penalty = np.clip(
                (above_dist - penalty_threshold) / penalty_threshold * max_penalty,
                0, max_penalty,
            )
            signal_pos[short_mask] = signal_pos[short_mask] * (1 - penalty[short_mask])

    # Apply baseline when flat
    is_flat = (signal_pos == 0)
    positions = signal_pos.copy()
    positions[is_flat] = np.where(
        macro_bull[is_flat] > 0.5,
        BULL_BASELINE,
        BEAR_BASELINE,
    )

    # Also apply distance penalty to bull baseline
    if penalty_mode in ("long_only", "both"):
        bull_base_mask = is_flat & (macro_bull > 0.5)
        # Shouldn't apply penalty to baseline in bull (above EMA), skip
        # Only penalize bear baseline if it's a long position... skip for baseline

    return df, positions, distance, macro_bull


def _apply_time_exit(pos_array, macro_bull, max_bars, counter_side="long"):
    """Force exit counter-trend trades after max_bars.

    counter_side="long": exits longs when in bear (macro_bull == 0)
    counter_side="short": exits shorts when in bull (macro_bull == 1)
    """
    result = pos_array.copy()
    bars_in_trade = 0
    in_counter_trend = False

    for i in range(len(result)):
        if counter_side == "long":
            is_counter = (result[i] == 1) and (macro_bull[i] < 0.5)
        else:
            is_counter = (result[i] == -1) and (macro_bull[i] > 0.5)

        if is_counter:
            bars_in_trade += 1
            if bars_in_trade > max_bars:
                result[i] = 0
                bars_in_trade = 0
        else:
            if result[i] != 0:
                bars_in_trade = 0  # in trade but not counter-trend, reset
            else:
                bars_in_trade = 0  # flat

    return result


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

    # Show distance distribution per year
    distance, macro_bull = build_macro_distance(df_4h, df_5m[["close"]], MACRO_EMA_PERIOD)
    print(f"\n  Distance from EMA({MACRO_EMA_PERIOD}) Distribution:")
    print(f"  {'Year':<6} {'Mean':>8} {'P25':>8} {'P75':>8} {'Max':>8} {'% >15%':>8}")
    print(f"  {'─'*6} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*8}")
    for year in sorted(df_5m.index.year.unique()):
        yr_mask = df_5m.index.year == year
        yr_dist = distance[yr_mask]
        below_mask = yr_dist > 0  # positive = below EMA
        pct_deep = (yr_dist > 0.15).mean() * 100
        print(f"  {year:<6} {yr_dist.mean():>+7.1%} {np.percentile(yr_dist, 25):>+7.1%}"
              f" {np.percentile(yr_dist, 75):>+7.1%} {yr_dist.max():>+7.1%} {pct_deep:>7.1f}%")

    print(f"\n  HODL: {h_ret:+,.1f}%")

    # ── Baseline comparison ──────────────────────────────────
    print(f"\n{'='*90}")
    print(f"  Distance from Mean Tests  (* = beats HODL)")
    print(f"{'='*90}")

    # Control: no penalty
    df, pos, _, _ = build_positions_with_distance_penalty(
        df_5m, df_4h, penalty_threshold=1.0, max_penalty=0.0,
    )
    r = run_backtest(df, pos, leverage=1)
    print(f"\n  CONTROL (no penalty):")
    print(f"    {r.total_return_pct:>+8.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}%  Trades={r.num_trades}")
    print(f"    {fmt_yearly(r, h_yb)}")

    # ── Distance Penalty Sweep ───────────────────────────────
    print(f"\n  ── Distance Penalty (long_only) ──")
    configs = [
        # (threshold, max_penalty)
        (0.05, 0.50),   # start penalty early, moderate
        (0.05, 0.80),   # start early, aggressive
        (0.10, 0.50),   # moderate distance, moderate penalty
        (0.10, 0.80),   # moderate distance, aggressive
        (0.15, 0.50),   # deep distance, moderate
        (0.15, 0.80),   # deep distance, aggressive
        (0.15, 1.00),   # deep distance, full block
        (0.20, 0.50),   # very deep, moderate
        (0.20, 0.80),   # very deep, aggressive
    ]

    best = None
    best_score = -999

    for thresh, max_pen in configs:
        df, pos, _, _ = build_positions_with_distance_penalty(
            df_5m, df_4h, penalty_threshold=thresh, max_penalty=max_pen,
        )
        r = run_backtest(df, pos, leverage=1)
        yb = yearly_breakdown(r)
        y2022 = yb[yb["year"] == 2022]["return_pct"].values
        y2022_str = f"{y2022[0]:+.1f}%" if len(y2022) > 0 else "N/A"

        score = r.sharpe
        if score > best_score:
            best_score = score
            best = (f"thresh={thresh:.0%} pen={max_pen:.0%}", r, pos, df)

        beats = "BEATS" if r.total_return_pct > h_ret else ""
        print(f"\n    thresh={thresh:.0%} pen={max_pen:.0%}: "
              f"{r.total_return_pct:>+8.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}%  "
              f"2022={y2022_str}  {beats}")
        print(f"      {fmt_yearly(r, h_yb)}")

    # ── Time-Based Exit Tests ────────────────────────────────
    print(f"\n  ── Time-Based Exit (counter-trend max bars) ──")
    time_configs = [
        # (max_bars, label)
        (288, "24h"),     # 288 x 5m = 24h
        (576, "48h"),     # 576 x 5m = 48h
        (864, "72h"),     # 3 days
        (1440, "5d"),     # 5 days
        (2016, "7d"),     # 7 days
    ]

    for max_bars, label in time_configs:
        df, pos, _, _ = build_positions_with_distance_penalty(
            df_5m, df_4h, penalty_threshold=1.0, max_penalty=0.0,
            time_exit_bars=max_bars,
        )
        r = run_backtest(df, pos, leverage=1)
        yb = yearly_breakdown(r)
        y2022 = yb[yb["year"] == 2022]["return_pct"].values
        y2022_str = f"{y2022[0]:+.1f}%" if len(y2022) > 0 else "N/A"

        beats = "BEATS" if r.total_return_pct > h_ret else ""
        print(f"\n    max={label} ({max_bars} bars): "
              f"{r.total_return_pct:>+8.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}%  "
              f"2022={y2022_str}  {beats}")
        print(f"      {fmt_yearly(r, h_yb)}")

    # ── Combined: Distance Penalty + Time Exit ───────────────
    print(f"\n  ── Combined: Best Distance + Time Exit ──")
    combined_configs = [
        (0.10, 0.80, 576),   # moderate + 48h
        (0.10, 0.80, 864),   # moderate + 72h
        (0.15, 0.80, 576),   # deep + 48h
        (0.15, 0.80, 864),   # deep + 72h
        (0.15, 0.50, 864),   # deep moderate + 72h
    ]

    for thresh, max_pen, max_bars in combined_configs:
        hours = max_bars * 5 / 60
        df, pos, _, _ = build_positions_with_distance_penalty(
            df_5m, df_4h, penalty_threshold=thresh, max_penalty=max_pen,
            time_exit_bars=max_bars,
        )
        r = run_backtest(df, pos, leverage=1)
        yb = yearly_breakdown(r)
        y2022 = yb[yb["year"] == 2022]["return_pct"].values
        y2022_str = f"{y2022[0]:+.1f}%" if len(y2022) > 0 else "N/A"

        beats = "BEATS" if r.total_return_pct > h_ret else ""
        print(f"\n    thresh={thresh:.0%} pen={max_pen:.0%} exit={hours:.0f}h: "
              f"{r.total_return_pct:>+8.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}%  "
              f"2022={y2022_str}  {beats}")
        print(f"      {fmt_yearly(r, h_yb)}")

    # ── Best result detail ───────────────────────────────────
    label, r_best, pos_best, df_best = best
    yb_best = yearly_breakdown(r_best)

    print(f"\n{'='*90}")
    print(f"  BEST DISTANCE PENALTY: {label}")
    print(f"{'='*90}")
    print(f"  Strategy: {r_best.total_return_pct:+,.1f}%  Sharpe: {r_best.sharpe:.2f}  MaxDD: {r_best.max_drawdown_pct:.1f}%")
    print(f"  HODL:     {h_ret:+,.1f}%")
    print(f"  Alpha:    {r_best.total_return_pct - h_ret:+,.1f}%")

    print(f"\n  {'Year':<6} {'Strat':>9} {'HODL':>9} {'Δ':>8}")
    print(f"  {'─'*6} {'─'*9} {'─'*9} {'─'*8}")
    for _, row in yb_best.iterrows():
        yr = int(row["year"])
        s_ret = row["return_pct"]
        hrow = h_yb[h_yb["year"] == yr]
        h_r = hrow.iloc[0]["return_pct"] if len(hrow) > 0 else 0
        delta = s_ret - h_r
        print(f"  {yr:<6} {s_ret:>+8.1f}% {h_r:>+8.1f}% {delta:>+7.1f}%")

    print()


if __name__ == "__main__":
    main()
