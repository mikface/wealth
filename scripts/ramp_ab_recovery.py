#!/usr/bin/env python3
"""Ramp+AB with recovery mechanism to fix the 2020 V-recovery problem.

Problem: AB(8%) trips during March 2020 crash, then sits in cash
while BTC rallies 600%+ from the low.

Fix ideas:
1. Market recovery: resume if BTC recovers X% from crash low
2. Time-based resume: resume after N days regardless
3. Macro flip: resume when macro EMA flips back to bull
4. Equity recovery: resume when strategy equity (at residual) recovers
5. Hybrid: resume on macro flip OR time limit, whichever first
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


def build_ensemble(df_5m, df_4h):
    """Build base ensemble positions + macro alignment."""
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

    # Macro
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

    positions = signal_pos.copy()
    positions[is_flat] = np.where(macro_bull[is_flat] > 0.5, 0.50, -0.25)

    return df, positions, macro_bull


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


def apply_ab_with_recovery(df, positions, macro_bull, max_loss=0.08, residual=0.05,
                            recovery_mode="macro", recovery_days=60,
                            market_recovery_pct=0.15, ramp_back_bars=2016):
    """Annual budget with smart recovery.

    recovery_mode options:
    - "none": no recovery (original behavior)
    - "macro": resume when macro flips to bull
    - "time": resume after recovery_days
    - "market": resume when BTC recovers market_recovery_pct from low since trip
    - "macro_or_time": resume on whichever comes first
    - "macro_and_ramp": resume on macro flip, but ramp back up gradually

    ramp_back_bars: when resuming, ramp from residual to full over this many bars
    """
    price_ret = df["close"].pct_change().fillna(0).values
    close = df["close"].values
    n = len(positions)
    filtered = positions.copy()
    years = df.index.year.values

    annual_equity = 1.0
    current_year = years[0]
    budget_blown = False
    trip_bar = 0
    trip_price_low = 0.0
    ramping_back = False
    ramp_start_bar = 0

    for i in range(1, n):
        if years[i] != current_year:
            current_year = years[i]
            annual_equity = 1.0
            budget_blown = False
            ramping_back = False

        if ramping_back:
            # Gradually ramp from residual back to full
            bars_since_ramp = i - ramp_start_bar
            ramp_pct = min(1.0, bars_since_ramp / ramp_back_bars)
            scale = residual + (1.0 - residual) * ramp_pct
            filtered[i] = positions[i] * scale
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)

            if ramp_pct >= 1.0:
                ramping_back = False

        elif budget_blown:
            filtered[i] = positions[i] * residual
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)

            # Track price low since trip
            if close[i] < trip_price_low:
                trip_price_low = close[i]

            # Check recovery conditions
            resume = False
            bars_since_trip = i - trip_bar
            days_since_trip = bars_since_trip / 288  # 288 5m bars per day

            if recovery_mode == "macro" and macro_bull[i] > 0.5:
                resume = True
            elif recovery_mode == "time" and days_since_trip >= recovery_days:
                resume = True
            elif recovery_mode == "market":
                if trip_price_low > 0:
                    recovery = (close[i] - trip_price_low) / trip_price_low
                    if recovery >= market_recovery_pct:
                        resume = True
            elif recovery_mode == "macro_or_time":
                if macro_bull[i] > 0.5 or days_since_trip >= recovery_days:
                    resume = True
            elif recovery_mode == "macro_and_ramp":
                if macro_bull[i] > 0.5:
                    resume = True

            if resume:
                budget_blown = False
                if ramp_back_bars > 0 and recovery_mode == "macro_and_ramp":
                    ramping_back = True
                    ramp_start_bar = i
                # Don't reset annual_equity — keep tracking for the year
        else:
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)
            if (1 - annual_equity) >= max_loss:
                budget_blown = True
                trip_bar = i
                trip_price_low = close[i]
                filtered[i] = positions[i] * residual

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
    print(f"    {r.total_return_pct:>+8.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}%{beats}")
    print(f"    {'  '.join(parts)}")
    return r, all_positive, worst


def main():
    print("Loading data...")
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")

    h_ret = (df_5m["close"].iloc[-1] / df_5m["close"].iloc[0] - 1) * 100
    h_yb = hodl_yearly(df_5m)
    print(f"  HODL: {h_ret:+,.1f}%  ({df_5m.index[0]} to {df_5m.index[-1]})")

    df, base_positions, macro_bull = build_ensemble(df_5m, df_4h)

    winners = []
    near = []

    def track(label, r, ap, w):
        if ap: winners.append((label, r, w))
        elif w > -8: near.append((label, r, w))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  CONTROL: Ramp(1m,25%) + AB(8%) no recovery")
    print(f"{'='*90}")

    ramp = apply_rampup(df, base_positions, 1, 0.25)
    pos = apply_ab_with_recovery(df, ramp, macro_bull, max_loss=0.08, residual=0.05,
                                  recovery_mode="none")
    r, ap, w = run_test("CONTROL: Ramp+AB(8%,no recovery)", df, pos, h_yb, h_ret)
    track("CONTROL", r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  MACRO RECOVERY (resume when 4h EMA200 flips bull)")
    print(f"{'='*90}")

    for ab in [0.05, 0.08, 0.10, 0.12, 0.15]:
        for res in [0.0, 0.05, 0.10]:
            ramp = apply_rampup(df, base_positions, 1, 0.25)
            pos = apply_ab_with_recovery(df, ramp, macro_bull, max_loss=ab, residual=res,
                                          recovery_mode="macro")
            label = f"Macro: AB({ab:.0%},res={res:.0%})"
            r, ap, w = run_test(label, df, pos, h_yb, h_ret)
            track(label, r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  TIME RECOVERY (resume after N days)")
    print(f"{'='*90}")

    for ab in [0.05, 0.08, 0.10]:
        for days in [30, 60, 90]:
            for res in [0.0, 0.05]:
                ramp = apply_rampup(df, base_positions, 1, 0.25)
                pos = apply_ab_with_recovery(df, ramp, macro_bull, max_loss=ab, residual=res,
                                              recovery_mode="time", recovery_days=days)
                label = f"Time({days}d): AB({ab:.0%},res={res:.0%})"
                r, ap, w = run_test(label, df, pos, h_yb, h_ret)
                track(label, r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  MARKET RECOVERY (resume when BTC recovers X% from low)")
    print(f"{'='*90}")

    for ab in [0.05, 0.08, 0.10]:
        for mrec in [0.10, 0.15, 0.20, 0.30]:
            for res in [0.0, 0.05]:
                ramp = apply_rampup(df, base_positions, 1, 0.25)
                pos = apply_ab_with_recovery(df, ramp, macro_bull, max_loss=ab, residual=res,
                                              recovery_mode="market", market_recovery_pct=mrec)
                label = f"Market({mrec:.0%}): AB({ab:.0%},res={res:.0%})"
                r, ap, w = run_test(label, df, pos, h_yb, h_ret)
                track(label, r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  MACRO OR TIME (whichever first)")
    print(f"{'='*90}")

    for ab in [0.05, 0.08, 0.10]:
        for days in [30, 60, 90]:
            for res in [0.0, 0.05]:
                ramp = apply_rampup(df, base_positions, 1, 0.25)
                pos = apply_ab_with_recovery(df, ramp, macro_bull, max_loss=ab, residual=res,
                                              recovery_mode="macro_or_time", recovery_days=days)
                label = f"MacroOrTime({days}d): AB({ab:.0%},res={res:.0%})"
                r, ap, w = run_test(label, df, pos, h_yb, h_ret)
                track(label, r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  MACRO + GRADUAL RAMP BACK")
    print(f"{'='*90}")

    for ab in [0.05, 0.08, 0.10]:
        for ramp_days in [7, 14, 30]:
            ramp_bars = ramp_days * 288
            for res in [0.0, 0.05]:
                ramp = apply_rampup(df, base_positions, 1, 0.25)
                pos = apply_ab_with_recovery(df, ramp, macro_bull, max_loss=ab, residual=res,
                                              recovery_mode="macro_and_ramp",
                                              ramp_back_bars=ramp_bars)
                label = f"MacroRamp({ramp_days}d): AB({ab:.0%},res={res:.0%})"
                r, ap, w = run_test(label, df, pos, h_yb, h_ret)
                track(label, r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  DIFFERENT RAMP-UP + RECOVERY COMBOS")
    print(f"{'='*90}")

    for ramp_months in [1, 2]:
        for start_scale in [0.10, 0.25]:
            ramp = apply_rampup(df, base_positions, ramp_months, start_scale)
            for ab in [0.05, 0.08, 0.10]:
                for mode, kwargs in [
                    ("macro", {}),
                    ("macro_or_time", {"recovery_days": 60}),
                    ("market", {"market_recovery_pct": 0.15}),
                ]:
                    pos = apply_ab_with_recovery(df, ramp, macro_bull, max_loss=ab,
                                                  residual=0.05, recovery_mode=mode, **kwargs)
                    label = f"Ramp({ramp_months}m,{start_scale:.0%})+AB({ab:.0%})+{mode}"
                    r, ap, w = run_test(label, df, pos, h_yb, h_ret)
                    track(label, r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n\n{'='*90}")
    if winners:
        print(f"  ★ ALL-YEARS-POSITIVE WINNERS ({len(winners)}) ★")
        print(f"{'='*90}")
        winners.sort(key=lambda x: x[1].sharpe, reverse=True)
        for label, r, w in winners[:20]:
            yb = yearly_breakdown(r)
            parts = [f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb.iterrows()]
            beats = "HODL" if r.total_return_pct > h_ret else ""
            print(f"\n  {label}")
            print(f"    {r.total_return_pct:>+8.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}% {beats}")
            print(f"    {'  '.join(parts)}")
    else:
        print(f"  No all-years-positive. Top configs by worst year:")
        print(f"{'='*90}")
        near.sort(key=lambda x: x[2], reverse=True)
        for label, r, w in near[:20]:
            yb = yearly_breakdown(r)
            parts = [f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb.iterrows()]
            beats = "HODL" if r.total_return_pct > h_ret else ""
            print(f"\n  {label}  (worst={w:+.1f}%)")
            print(f"    {r.total_return_pct:>+8.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}% {beats}")
            print(f"    {'  '.join(parts)}")

    print()


if __name__ == "__main__":
    main()
