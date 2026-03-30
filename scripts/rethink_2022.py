#!/usr/bin/env python3
"""Rethink 2022: asymmetric post-trip behavior.

Problem: Budget trips in early 2022, then sits in cash while BTC drops
another 60%. That's wasted edge — we KNOW it's a bear market.

Fix: After budget trips, check macro regime:
  - Bear macro → flip to SHORT position (ride the decline)
  - Bull macro → resume normal trading (catch V-recovery)

This should:
  - 2022: trip early, flip short, profit from -60% decline → positive year
  - 2020: trip on COVID crash, but macro flips bull quickly → resume longs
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

    # Multiple macro EMAs
    macros = {}
    for period in [50, 100, 200]:
        df_4h_c = df_4h.copy()
        df_4h_c["macro_ema"] = ema(df_4h_c["close"], period)
        df_4h_c["macro_bull"] = (df_4h_c["close"] > df_4h_c["macro_ema"]).astype(float)
        cols = df_4h_c[["macro_bull"]].copy()
        cols.columns = [f"bull_{period}"]
        cols.index = cols.index + pd.Timedelta(hours=4)
        if df.index.dtype != cols.index.dtype:
            cols.index = cols.index.as_unit(df.index.unit)
        aligned = pd.merge_asof(df[["close"]], cols, left_index=True, right_index=True, direction="backward")
        macros[period] = aligned[f"bull_{period}"].fillna(0).values

    # Base positions using EMA200 macro
    positions = signal_pos.copy()
    positions[is_flat] = np.where(macros[200][is_flat] > 0.5, 0.50, -0.25)

    return df, positions, macros


def apply_rampup(df, positions, ramp_months=1, start_scale=0.25):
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


def apply_asymmetric_budget(df, positions, macro_bull, max_loss=0.08,
                             bear_post_trip=-0.25,  # short position after trip in bear
                             bull_residual=0.05,     # residual in bull (before macro recovery)
                             bull_recovery=True,     # resume on macro bull flip
                             bear_trip_ema=200):     # which EMA for bear detection post-trip
    """Annual budget with asymmetric post-trip behavior.

    Normal: trade with full positions.
    Trip + bear macro → switch to bear_post_trip (negative = short).
    Trip + bull macro → bull_residual, resume when macro flips bull.

    On resume: reset the trip threshold to current equity level so we
    don't immediately re-trip. Allow fresh max_loss from resume point.

    The key: in 2022, after trip, we SHORT the bear market.
    In 2020, after trip, macro quickly flips bull → resume normal.
    """
    price_ret = df["close"].pct_change().fillna(0).values
    n = len(positions)
    filtered = positions.copy()
    years = df.index.year.values

    annual_equity = 1.0
    current_year = years[0]
    budget_blown = False
    trip_equity = 1.0  # equity at which budget tripped
    resumed_this_year = False  # prevent multiple resume cycles

    for i in range(1, n):
        if years[i] != current_year:
            current_year = years[i]
            annual_equity = 1.0
            budget_blown = False
            resumed_this_year = False
            trip_equity = 1.0

        is_bull = macro_bull[i] > 0.5

        if budget_blown:
            if is_bull and bull_recovery and not resumed_this_year:
                # Resume normal trading when macro flips bull
                budget_blown = False
                resumed_this_year = True
                # Reset trip threshold: allow another max_loss from HERE
                trip_equity = annual_equity
                # Keep original position for this bar
            elif not is_bull:
                # Bear: hold short position
                filtered[i] = bear_post_trip
            else:
                # Bull but already resumed once this year, or no recovery
                filtered[i] = positions[i] * bull_residual

            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)
        else:
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)

            # Check if we've lost max_loss from trip_equity (or start of year)
            loss_from_ref = (trip_equity - annual_equity) / trip_equity
            if loss_from_ref >= max_loss:
                budget_blown = True
                trip_equity = annual_equity
                if is_bull:
                    filtered[i] = positions[i] * bull_residual
                else:
                    filtered[i] = bear_post_trip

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
    all_positive = all(row["return_pct"] > 0 for _, row in yb.iterrows())
    worst = min(row["return_pct"] for _, row in yb.iterrows())
    tag = " ★ALL+★" if all_positive else ""
    beats = " HODL" if r.total_return_pct > h_ret else ""

    parts = [f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb.iterrows()]
    print(f"\n  {label}{tag}")
    print(f"    {r.total_return_pct:>+9.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}%"
          f"  Tr={r.num_trades}{beats}")
    print(f"    {'  '.join(parts)}")
    return r, all_positive, worst


def main():
    print("Loading data...")
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")

    h_ret = (df_5m["close"].iloc[-1] / df_5m["close"].iloc[0] - 1) * 100
    h_yb = hodl_yearly(df_5m)
    print(f"  HODL: {h_ret:+,.1f}%  ({df_5m.index[0].year}-{df_5m.index[-1].year})")

    df, base_positions, macros = build_ensemble(df_5m, df_4h)

    winners = []
    near = []

    def track(label, r, ap, w):
        if ap: winners.append((label, r, w))
        elif w > -15: near.append((label, r, w))

    # Control
    print(f"\n{'='*90}")
    print(f"  CONTROL")
    print(f"{'='*90}")

    ramp = apply_rampup(df, base_positions, 1, 0.25)
    r_ctrl = run_backtest(df, ramp, leverage=1)
    yb_ctrl = yearly_breakdown(r_ctrl)
    print(f"\n  Base (no budget):")
    print(f"    {r_ctrl.total_return_pct:>+9.1f}%  Sh={r_ctrl.sharpe:.2f}  DD={r_ctrl.max_drawdown_pct:.1f}%")
    parts = [f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb_ctrl.iterrows()]
    print(f"    {'  '.join(parts)}")

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  ASYMMETRIC: Trip → SHORT in bear, RESUME in bull")
    print(f"{'='*90}")

    for ab in [0.03, 0.05, 0.08, 0.10, 0.12]:
        for short_size in [-0.10, -0.15, -0.20, -0.25, -0.30, -0.40, -0.50]:
            for bull_res in [0.05, 0.10]:
                for macro_p in [200]:
                    ramp = apply_rampup(df, base_positions, 1, 0.25)
                    pos = apply_asymmetric_budget(
                        df, ramp, macros[macro_p],
                        max_loss=ab, bear_post_trip=short_size,
                        bull_residual=bull_res, bull_recovery=True,
                    )
                    label = f"AB({ab:.0%}) bear→{short_size:+.0%} bull_res={bull_res:.0%}"
                    r, ap, w = run_test(label, df, pos, h_yb, h_ret)
                    track(label, r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  FASTER BEAR DETECTION (EMA50/100 for post-trip)")
    print(f"{'='*90}")

    # Use faster EMA to detect bear EARLIER, flip to short sooner
    for ab in [0.05, 0.08, 0.10]:
        for short_size in [-0.20, -0.25, -0.30]:
            for macro_p in [50, 100]:
                ramp = apply_rampup(df, base_positions, 1, 0.25)
                pos = apply_asymmetric_budget(
                    df, ramp, macros[macro_p],
                    max_loss=ab, bear_post_trip=short_size,
                    bull_residual=0.05, bull_recovery=True,
                )
                label = f"AB({ab:.0%}) EMA{macro_p} bear→{short_size:+.0%}"
                r, ap, w = run_test(label, df, pos, h_yb, h_ret)
                track(label, r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  RAMP VARIATIONS + ASYMMETRIC")
    print(f"{'='*90}")

    for ramp_m, start_s in [(1, 0.10), (1, 0.25), (2, 0.10), (2, 0.25)]:
        for ab in [0.05, 0.08]:
            for short_size in [-0.20, -0.25, -0.30]:
                ramp = apply_rampup(df, base_positions, ramp_m, start_s)
                pos = apply_asymmetric_budget(
                    df, ramp, macros[200],
                    max_loss=ab, bear_post_trip=short_size,
                    bull_residual=0.05, bull_recovery=True,
                )
                label = f"Ramp({ramp_m}m,{start_s:.0%})+AB({ab:.0%}) bear→{short_size:+.0%}"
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
