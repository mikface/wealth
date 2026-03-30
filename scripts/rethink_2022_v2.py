#!/usr/bin/env python3
"""Rethink 2022 V2: graduated short ramp after budget trip.

Key insight: Can't tell V-crash from sustained bear at trip time.
Solution: After trip in bear, GRADUALLY ramp into short.
- Week 1: -5% short (minimal damage if V-recovery)
- Month 1: -15% short
- Month 2+: -25% short (full bear exposure)
V-recovery (2020): macro flips bull before short gets large → resume
Sustained bear (2022): short gradually grows → profits from decline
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


def build_ensemble(df_5m, df_4h):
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
    signal_pos = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)
    is_flat = signal_pos == 0

    df_4h_c = df_4h.copy()
    df_4h_c["macro_ema"] = ema(df_4h_c["close"], 200)
    df_4h_c["macro_bull"] = (df_4h_c["close"] > df_4h_c["macro_ema"]).astype(float)
    cols = df_4h_c[["macro_bull"]].copy()
    cols.index = cols.index + pd.Timedelta(hours=4)
    if df.index.dtype != cols.index.dtype:
        cols.index = cols.index.as_unit(df.index.unit)
    aligned = pd.merge_asof(df[["close"]], cols, left_index=True, right_index=True, direction="backward")
    macro_bull = aligned["macro_bull"].fillna(0).values

    positions = signal_pos.copy()
    positions[is_flat] = np.where(macro_bull[is_flat] > 0.5, 0.50, -0.25)
    return df, positions, macro_bull


def apply_rampup(df, positions, ramp_months=1, start_scale=0.25):
    months = df.index.month.values
    years = df.index.year.values
    filtered = positions.copy()
    cur_year = years[0]
    start_month = months[0]
    for i in range(len(filtered)):
        if years[i] != cur_year:
            cur_year = years[i]
            start_month = months[i]
        months_in = months[i] - start_month
        if months_in < 0: months_in += 12
        if months_in < ramp_months:
            scale = start_scale + (1.0 - start_scale) * (months_in / ramp_months)
            filtered[i] = positions[i] * scale
    return filtered


def apply_graduated_short_budget(df, positions, macro_bull, max_loss=0.08,
                                  bull_residual=0.05,
                                  short_start=-0.05,    # initial short after trip
                                  short_max=-0.30,       # max short after ramp
                                  short_ramp_days=60,    # days to ramp from start to max
                                  ):
    """Annual budget with graduated short ramp in bear.

    After trip in bear:
    - Start at short_start (small short)
    - Linearly ramp to short_max over short_ramp_days
    - If macro flips bull during ramp, resume normal trading

    This means:
    - 2020 V-recovery: trips, goes -5% short, macro flips bull in ~1 month
      → small loss from short, then resumes normal → captures recovery
    - 2022 sustained bear: trips, ramps to -30% short over 2 months
      → captures the multi-month decline
    """
    price_ret = df["close"].pct_change().fillna(0).values
    n = len(positions)
    filtered = positions.copy()
    years = df.index.year.values

    annual_equity = 1.0
    cur_year = years[0]
    budget_blown = False
    trip_bar = 0
    trip_equity = 1.0
    resumed_this_year = False

    for i in range(1, n):
        if years[i] != cur_year:
            cur_year = years[i]
            annual_equity = 1.0
            budget_blown = False
            resumed_this_year = False
            trip_equity = 1.0

        is_bull = macro_bull[i] > 0.5

        if budget_blown:
            if is_bull and not resumed_this_year:
                # Macro flipped bull: resume normal
                budget_blown = False
                resumed_this_year = True
                trip_equity = annual_equity
            elif is_bull:
                # Already resumed once, stay at residual
                filtered[i] = positions[i] * bull_residual
            else:
                # Bear: graduated short ramp
                days_since_trip = (i - trip_bar) / 288
                ramp_pct = min(1.0, days_since_trip / short_ramp_days)
                short_size = short_start + (short_max - short_start) * ramp_pct
                filtered[i] = short_size

            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)
        else:
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)
            loss = (trip_equity - annual_equity) / trip_equity
            if loss >= max_loss:
                budget_blown = True
                trip_bar = i
                trip_equity = annual_equity
                if is_bull:
                    filtered[i] = positions[i] * bull_residual
                else:
                    filtered[i] = short_start

    return filtered


def hodl_yearly(df):
    rows = []
    for year in sorted(df.index.year.unique()):
        yr = df[df.index.year == year]
        ret = (yr["close"].iloc[-1] / yr["close"].iloc[0] - 1) * 100
        rows.append({"year": year, "return_pct": ret})
    return pd.DataFrame(rows)


def run_test(label, df, positions, h_yb, h_ret):
    r = run_backtest(df, positions, leverage=1)
    yb = yearly_breakdown(r)
    ap = all(row["return_pct"] > 0 for _, row in yb.iterrows())
    worst = min(row["return_pct"] for _, row in yb.iterrows())
    tag = " ★ALL+★" if ap else ""
    beats = " HODL" if r.total_return_pct > h_ret else ""
    parts = [f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb.iterrows()]
    print(f"\n  {label}{tag}")
    print(f"    {r.total_return_pct:>+9.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}%"
          f"  Tr={r.num_trades}{beats}")
    print(f"    {'  '.join(parts)}")
    return r, ap, worst


def main():
    print("Loading data...")
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")
    h_ret = (df_5m["close"].iloc[-1] / df_5m["close"].iloc[0] - 1) * 100
    h_yb = hodl_yearly(df_5m)
    print(f"  HODL: {h_ret:+,.1f}%")

    df, base_positions, macro_bull = build_ensemble(df_5m, df_4h)

    winners = []
    near = []

    def track(label, r, ap, w):
        if ap: winners.append((label, r, w))
        elif w > -15: near.append((label, r, w))

    # Control
    ramp = apply_rampup(df, base_positions, 1, 0.25)
    r, _, _ = run_test("CONTROL (no budget)", df, ramp, h_yb, h_ret)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  GRADUATED SHORT RAMP")
    print(f"{'='*90}")

    for ab in [0.03, 0.05, 0.08, 0.10]:
        for short_start in [-0.03, -0.05, -0.10]:
            for short_max in [-0.15, -0.20, -0.25, -0.30, -0.40]:
                if short_max >= short_start:
                    continue
                for ramp_days in [30, 60, 90]:
                    for bull_res in [0.05]:
                        ramp = apply_rampup(df, base_positions, 1, 0.25)
                        pos = apply_graduated_short_budget(
                            df, ramp, macro_bull, max_loss=ab,
                            bull_residual=bull_res,
                            short_start=short_start, short_max=short_max,
                            short_ramp_days=ramp_days,
                        )
                        label = (f"AB({ab:.0%}) {short_start:+.0%}→{short_max:+.0%} "
                                 f"over {ramp_days}d")
                        r, ap, w = run_test(label, df, pos, h_yb, h_ret)
                        track(label, r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n\n{'='*90}")
    if winners:
        print(f"  ★ ALL-YEARS-POSITIVE WINNERS ({len(winners)}) ★")
        print(f"{'='*90}")
        winners.sort(key=lambda x: x[1].sharpe, reverse=True)
        for label, r, w in winners[:25]:
            yb = yearly_breakdown(r)
            parts = [f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb.iterrows()]
            beats = "HODL" if r.total_return_pct > h_ret else ""
            print(f"\n  {label}")
            print(f"    {r.total_return_pct:>+9.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}%"
                  f"  Tr={r.num_trades} {beats}")
            print(f"    {'  '.join(parts)}")
    else:
        print(f"  No all-years-positive. Best by worst year:")
        print(f"{'='*90}")
        near.sort(key=lambda x: x[2], reverse=True)
        for label, r, w in near[:20]:
            yb = yearly_breakdown(r)
            parts = [f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb.iterrows()]
            beats = "HODL" if r.total_return_pct > h_ret else ""
            print(f"\n  {label}  (worst={w:+.1f}%)")
            print(f"    {r.total_return_pct:>+9.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}%"
                  f"  Tr={r.num_trades} {beats}")
            print(f"    {'  '.join(parts)}")

    print()


if __name__ == "__main__":
    main()
