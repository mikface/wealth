#!/usr/bin/env python3
"""Hunt for an all-years-profitable configuration.

Tests multiple approaches to eliminate the 2022 loss:
1. Bear cash (0% baseline in bear)
2. Signal gating (block counter-trend)
3. Volatility scaling (inverse vol position sizing)
4. Equity curve overlay (reduce when losing)
5. Drawdown-based scaling
6. Momentum-based continuous baseline
7. Best combinations
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.indicators.technical import ema
from src.backtest.engine import run_backtest, yearly_breakdown, _sharpe, _max_drawdown, _periods_per_year


LONG_PARAMS = ScalpV2Params(
    ema_pullback=63, rsi_period=28, rsi_threshold=30,
    ema_fast=63, ema_slow=300, confluence_threshold=6,
)
SHORT_PARAMS = ScalpV2Params(
    ema_pullback=100, rsi_period=32, rsi_threshold=25,
    ema_fast=20, ema_slow=100, confluence_threshold=8,
)


def get_signals_and_macro(df_5m, df_4h, macro_ema=200):
    """Extract ScalpV2 signals, position arrays, and macro alignment."""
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

    # Macro alignment
    df_4h_c = df_4h.copy()
    df_4h_c["macro_ema"] = ema(df_4h_c["close"], macro_ema)
    df_4h_c["macro_bull"] = (df_4h_c["close"] > df_4h_c["macro_ema"]).astype(float)
    # Distance from mean (positive = below EMA)
    df_4h_c["distance"] = (df_4h_c["macro_ema"] - df_4h_c["close"]) / df_4h_c["macro_ema"]
    # Momentum: 4h returns over lookback
    df_4h_c["momentum"] = df_4h_c["close"].pct_change(50)  # ~8 days of 4h bars
    # Realized volatility (annualized from 4h)
    df_4h_c["rvol"] = df_4h_c["close"].pct_change().rolling(50).std() * np.sqrt(6 * 365.25)

    macro_cols = df_4h_c[["macro_bull", "distance", "momentum", "rvol"]].copy()
    macro_cols.index = macro_cols.index + pd.Timedelta(hours=4)
    if df.index.dtype != macro_cols.index.dtype:
        macro_cols.index = macro_cols.index.as_unit(df.index.unit)

    aligned = pd.merge_asof(
        df[["close"]], macro_cols,
        left_index=True, right_index=True, direction="backward",
    )

    return (
        df, long_pos, short_pos,
        aligned["macro_bull"].fillna(0).values,
        aligned["distance"].fillna(0).values,
        aligned["momentum"].fillna(0).values,
        aligned["rvol"].fillna(0.5).values,
    )


def build_control(df, long_pos, short_pos, macro_bull):
    """Original production ensemble: +309% baseline."""
    signal_pos = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)
    is_flat = signal_pos == 0
    positions = signal_pos.copy()
    positions[is_flat] = np.where(macro_bull[is_flat] > 0.5, 0.50, -0.25)
    return positions


def build_bear_cash(df, long_pos, short_pos, macro_bull):
    """Bear macro → 0% (cash). Bull macro → 50% baseline."""
    signal_pos = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)
    is_flat = signal_pos == 0
    positions = signal_pos.copy()
    positions[is_flat] = np.where(macro_bull[is_flat] > 0.5, 0.50, 0.0)
    return positions


def build_bear_cash_no_longs(df, long_pos, short_pos, macro_bull):
    """Bear → cash baseline + block longs. Bull → 50% + all signals."""
    # Block longs in bear
    gated_long = long_pos.copy()
    gated_long[macro_bull < 0.5] = 0

    signal_pos = np.where(gated_long != 0, gated_long, short_pos).astype(np.float64)
    is_flat = signal_pos == 0
    positions = signal_pos.copy()
    positions[is_flat] = np.where(macro_bull[is_flat] > 0.5, 0.50, 0.0)
    return positions


def build_bear_short_only(df, long_pos, short_pos, macro_bull):
    """Bear → short signals only + -25% baseline. Bull → all signals + 50%."""
    gated_long = long_pos.copy()
    gated_long[macro_bull < 0.5] = 0

    signal_pos = np.where(gated_long != 0, gated_long, short_pos).astype(np.float64)
    is_flat = signal_pos == 0
    positions = signal_pos.copy()
    positions[is_flat] = np.where(macro_bull[is_flat] > 0.5, 0.50, -0.25)
    return positions


def build_bear_aggro_short(df, long_pos, short_pos, macro_bull):
    """Bear → block longs, -50% short baseline. Bull → 50% baseline."""
    gated_long = long_pos.copy()
    gated_long[macro_bull < 0.5] = 0

    signal_pos = np.where(gated_long != 0, gated_long, short_pos).astype(np.float64)
    is_flat = signal_pos == 0
    positions = signal_pos.copy()
    positions[is_flat] = np.where(macro_bull[is_flat] > 0.5, 0.50, -0.50)
    return positions


def build_momentum_baseline(df, long_pos, short_pos, momentum, macro_bull):
    """Continuous momentum-based baseline instead of binary bull/bear.

    baseline = clip(momentum * scale, -0.5, 0.5)
    Positive momentum → long baseline, negative → short baseline.
    """
    signal_pos = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)
    is_flat = signal_pos == 0
    positions = signal_pos.copy()

    # Scale momentum to [-0.5, 0.5] range
    # momentum is ~8-day return, typically -0.3 to +0.3
    baseline = np.clip(momentum * 2.0, -0.50, 0.50)
    positions[is_flat] = baseline[is_flat]
    return positions


def build_vol_scaled(df, long_pos, short_pos, macro_bull, rvol):
    """Scale all positions inversely with realized volatility."""
    signal_pos = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)
    is_flat = signal_pos == 0
    positions = signal_pos.copy()
    positions[is_flat] = np.where(macro_bull[is_flat] > 0.5, 0.50, -0.25)

    # Normalize vol: median rvol ≈ 0.5-0.8
    # Scale: when vol = median, scale = 1.0; when vol = 2x median, scale = 0.5
    med_vol = np.median(rvol[rvol > 0])
    vol_scale = np.clip(med_vol / np.maximum(rvol, 0.01), 0.1, 2.0)
    positions = positions * vol_scale
    return positions


def apply_equity_curve_filter(df, positions, sma_period=1000, mode="half"):
    """Reduce positions when equity is below its SMA.

    mode="half": reduce to 50% when below SMA
    mode="scale": linearly scale from 100% (at SMA) to 20% (at SMA * 0.8)
    """
    price_ret = df["close"].pct_change().fillna(0).values
    pos = positions.copy()
    n = len(pos)

    equity = np.ones(n)
    filtered_pos = pos.copy()
    eq_sma = np.ones(n)

    for i in range(1, n):
        ret = filtered_pos[i-1] * price_ret[i]
        equity[i] = equity[i-1] * (1 + ret)

        # Simple moving average of equity
        start = max(0, i - sma_period + 1)
        eq_sma[i] = equity[start:i+1].mean()

        if equity[i] < eq_sma[i]:
            if mode == "half":
                filtered_pos[i] = pos[i] * 0.5
            elif mode == "scale":
                ratio = equity[i] / eq_sma[i]
                scale = max(0.2, min(1.0, (ratio - 0.8) / 0.2))
                filtered_pos[i] = pos[i] * scale

    return filtered_pos


def apply_drawdown_scaling(df, positions, max_dd_threshold=0.30, min_scale=0.1):
    """Scale positions based on current drawdown from peak equity.

    At 0% drawdown: full size
    At max_dd_threshold: min_scale size
    Linear interpolation between.
    """
    price_ret = df["close"].pct_change().fillna(0).values
    pos = positions.copy()
    n = len(pos)

    equity = np.ones(n)
    peak_equity = np.ones(n)
    filtered_pos = pos.copy()

    for i in range(1, n):
        ret = filtered_pos[i-1] * price_ret[i]
        equity[i] = equity[i-1] * (1 + ret)
        peak_equity[i] = max(peak_equity[i-1], equity[i])

        dd = (peak_equity[i] - equity[i]) / peak_equity[i]
        if dd > 0.02:  # only activate after 2% DD
            scale = max(min_scale, 1.0 - (dd / max_dd_threshold) * (1.0 - min_scale))
            filtered_pos[i] = pos[i] * scale

    return filtered_pos


def run_and_report(label, df, positions, h_yb, h_ret):
    """Run backtest and return formatted results."""
    r = run_backtest(df, positions, leverage=1)
    yb = yearly_breakdown(r)

    yearly_rets = {}
    all_positive = True
    for _, row in yb.iterrows():
        yr = int(row["year"])
        yearly_rets[yr] = row["return_pct"]
        if row["return_pct"] < 0:
            all_positive = False

    tag = "ALL+" if all_positive else ""
    beats = "HODL" if r.total_return_pct > h_ret else ""

    parts = []
    for _, row in yb.iterrows():
        yr = int(row["year"])
        s = row["return_pct"]
        hrow = h_yb[h_yb["year"] == yr]
        h = hrow.iloc[0]["return_pct"] if len(hrow) > 0 else 0
        marker = "+" if s > 0 else "-"
        parts.append(f"{yr}:{s:>+6.1f}%")

    yearly_str = "  ".join(parts)

    print(f"\n  {label}")
    print(f"    {r.total_return_pct:>+8.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}%  "
          f"Trades={r.num_trades}  {beats} {tag}")
    print(f"    {yearly_str}")

    return r, yb, all_positive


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

    h_ret = (df_5m["close"].iloc[-1] / df_5m["close"].iloc[0] - 1) * 100
    h_yb = hodl_yearly(df_5m)

    # ── Extract signals and macro data ────────────────────────
    print("Generating signals...")
    df, long_pos, short_pos, macro_bull, distance, momentum, rvol = \
        get_signals_and_macro(df_5m, df_4h, macro_ema=200)

    # Also get faster macro for gating
    _, _, _, macro_bull_50, _, _, _ = get_signals_and_macro(df_5m, df_4h, macro_ema=50)
    _, _, _, macro_bull_100, _, _, _ = get_signals_and_macro(df_5m, df_4h, macro_ema=100)

    print(f"  HODL: {h_ret:+,.1f}%")

    winners = []

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  PHASE 1: BASE CONFIGURATIONS")
    print(f"{'='*90}")

    r, yb, ap = run_and_report("CONTROL (production ensemble)",
        df, build_control(df, long_pos, short_pos, macro_bull), h_yb, h_ret)
    if ap: winners.append(("CONTROL", r))

    r, yb, ap = run_and_report("Bear → Cash (0% baseline)",
        df, build_bear_cash(df, long_pos, short_pos, macro_bull), h_yb, h_ret)
    if ap: winners.append(("Bear Cash", r))

    r, yb, ap = run_and_report("Bear → Cash + Block Longs",
        df, build_bear_cash_no_longs(df, long_pos, short_pos, macro_bull), h_yb, h_ret)
    if ap: winners.append(("Bear Cash No Longs", r))

    r, yb, ap = run_and_report("Bear → Short Only + -25% baseline",
        df, build_bear_short_only(df, long_pos, short_pos, macro_bull), h_yb, h_ret)
    if ap: winners.append(("Bear Short Only", r))

    r, yb, ap = run_and_report("Bear → Block Longs + -50% short baseline",
        df, build_bear_aggro_short(df, long_pos, short_pos, macro_bull), h_yb, h_ret)
    if ap: winners.append(("Bear Aggro Short", r))

    r, yb, ap = run_and_report("Momentum Baseline (continuous)",
        df, build_momentum_baseline(df, long_pos, short_pos, momentum, macro_bull), h_yb, h_ret)
    if ap: winners.append(("Momentum Baseline", r))

    r, yb, ap = run_and_report("Vol-Scaled Positions",
        df, build_vol_scaled(df, long_pos, short_pos, macro_bull, rvol), h_yb, h_ret)
    if ap: winners.append(("Vol Scaled", r))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  PHASE 2: EQUITY CURVE OVERLAYS")
    print(f"{'='*90}")

    base_configs = [
        ("Control", build_control(df, long_pos, short_pos, macro_bull)),
        ("Bear Cash", build_bear_cash(df, long_pos, short_pos, macro_bull)),
        ("Bear Cash+NoLongs", build_bear_cash_no_longs(df, long_pos, short_pos, macro_bull)),
        ("Bear ShortOnly", build_bear_short_only(df, long_pos, short_pos, macro_bull)),
    ]

    for base_name, base_pos in base_configs:
        for sma in [500, 1000, 2000]:
            pos = apply_equity_curve_filter(df, base_pos, sma_period=sma, mode="half")
            label = f"{base_name} + EQ(half, SMA={sma})"
            r, yb, ap = run_and_report(label, df, pos, h_yb, h_ret)
            if ap: winners.append((label, r))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  PHASE 3: DRAWDOWN SCALING OVERLAYS")
    print(f"{'='*90}")

    for base_name, base_pos in base_configs:
        for max_dd in [0.15, 0.25, 0.35]:
            pos = apply_drawdown_scaling(df, base_pos, max_dd_threshold=max_dd, min_scale=0.1)
            label = f"{base_name} + DD-scale(max={max_dd:.0%})"
            r, yb, ap = run_and_report(label, df, pos, h_yb, h_ret)
            if ap: winners.append((label, r))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  PHASE 4: FASTER MACRO EMA FOR GATING")
    print(f"{'='*90}")

    for ema_period, mb in [(50, macro_bull_50), (100, macro_bull_100), (200, macro_bull)]:
        pos = build_bear_cash_no_longs(df, long_pos, short_pos, mb)
        label = f"Bear Cash+NoLongs (EMA={ema_period})"
        r, yb, ap = run_and_report(label, df, pos, h_yb, h_ret)
        if ap: winners.append((label, r))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  PHASE 5: VOL-SCALED BEAR + EQUITY CURVE COMBOS")
    print(f"{'='*90}")

    # Vol-scaled with different bear baselines
    for bear_base in [0.0, -0.25, -0.50]:
        signal_pos = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)
        is_flat = signal_pos == 0
        base_pos = signal_pos.copy()
        base_pos[is_flat] = np.where(macro_bull[is_flat] > 0.5, 0.50, bear_base)

        # Vol scale
        med_vol = np.median(rvol[rvol > 0])
        vol_scale = np.clip(med_vol / np.maximum(rvol, 0.01), 0.1, 2.0)
        vol_pos = base_pos * vol_scale

        for sma in [1000, 2000]:
            pos = apply_equity_curve_filter(df, vol_pos, sma_period=sma, mode="half")
            label = f"VolScale + Bear({bear_base:+.0%}) + EQ(half,{sma})"
            r, yb, ap = run_and_report(label, df, pos, h_yb, h_ret)
            if ap: winners.append((label, r))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  PHASE 6: GATED + EQUITY CURVE + VOL SCALING")
    print(f"{'='*90}")

    # The kitchen sink: gate longs in bear, cash baseline in bear, vol scale, equity curve
    for ema_period, mb in [(100, macro_bull_100), (200, macro_bull)]:
        gated_long = long_pos.copy()
        gated_long[mb < 0.5] = 0
        signal_pos = np.where(gated_long != 0, gated_long, short_pos).astype(np.float64)
        is_flat = signal_pos == 0
        base_pos = signal_pos.copy()
        base_pos[is_flat] = np.where(mb[is_flat] > 0.5, 0.50, 0.0)

        # Vol scale
        med_vol = np.median(rvol[rvol > 0])
        vol_scale = np.clip(med_vol / np.maximum(rvol, 0.01), 0.15, 1.5)
        vol_pos = base_pos * vol_scale

        for sma in [1000, 2000]:
            pos = apply_equity_curve_filter(df, vol_pos, sma_period=sma, mode="half")
            label = f"Gated(EMA{ema_period})+Cash+Vol+EQ({sma})"
            r, yb, ap = run_and_report(label, df, pos, h_yb, h_ret)
            if ap: winners.append((label, r))

    # Also try with drawdown scaling instead of EQ curve
    for ema_period, mb in [(100, macro_bull_100), (200, macro_bull)]:
        gated_long = long_pos.copy()
        gated_long[mb < 0.5] = 0
        signal_pos = np.where(gated_long != 0, gated_long, short_pos).astype(np.float64)
        is_flat = signal_pos == 0
        base_pos = signal_pos.copy()
        base_pos[is_flat] = np.where(mb[is_flat] > 0.5, 0.50, 0.0)

        for max_dd in [0.20, 0.30]:
            pos = apply_drawdown_scaling(df, base_pos, max_dd_threshold=max_dd, min_scale=0.15)
            label = f"Gated(EMA{ema_period})+Cash+DD({max_dd:.0%})"
            r, yb, ap = run_and_report(label, df, pos, h_yb, h_ret)
            if ap: winners.append((label, r))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  PHASE 7: MOMENTUM BASELINE + OVERLAYS")
    print(f"{'='*90}")

    mom_pos = build_momentum_baseline(df, long_pos, short_pos, momentum, macro_bull)
    for sma in [1000, 2000]:
        pos = apply_equity_curve_filter(df, mom_pos, sma_period=sma, mode="half")
        label = f"MomentumBaseline + EQ(half,{sma})"
        r, yb, ap = run_and_report(label, df, pos, h_yb, h_ret)
        if ap: winners.append((label, r))

    for max_dd in [0.20, 0.30]:
        pos = apply_drawdown_scaling(df, mom_pos, max_dd_threshold=max_dd, min_scale=0.15)
        label = f"MomentumBaseline + DD({max_dd:.0%})"
        r, yb, ap = run_and_report(label, df, pos, h_yb, h_ret)
        if ap: winners.append((label, r))

    # ═══════════════════════════════════════════════════════════
    print(f"\n\n{'='*90}")
    print(f"  ★ ALL-YEARS-POSITIVE WINNERS ★")
    print(f"{'='*90}")

    if not winners:
        print("\n  No configuration achieved all-years-positive returns.")
        print("  Showing top 5 by Sharpe from all tests...")
    else:
        winners.sort(key=lambda x: x[1].total_return_pct, reverse=True)
        for label, r in winners:
            yb = yearly_breakdown(r)
            parts = []
            for _, row in yb.iterrows():
                parts.append(f"{int(row['year'])}:{row['return_pct']:>+6.1f}%")
            print(f"\n  {label}")
            print(f"    {r.total_return_pct:>+8.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}%")
            print(f"    {'  '.join(parts)}")

    print()


if __name__ == "__main__":
    main()
