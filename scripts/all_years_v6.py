#!/usr/bin/env python3
"""All-years-profitable V6: fundamentally different approaches.

V1-V5 failed because ScalpV2 + budget/VT combos can't make 2022 positive
without killing other years. The calendar-year budget is too blunt.

New ideas:
1. Pure trend-following: no ScalpV2, just 4h EMA crossover with vol targeting
2. Dual-EMA market timing overlay (non-calendar, only cash during actual downtrends)
3. Trend-following + ScalpV2 alpha: trend sets direction, ScalpV2 adds timing
4. Momentum strategy: long when momentum positive, short when negative
5. Risk parity with drawdown brake: target constant vol, emergency brake on equity DD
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


def get_scalp_data(df_5m, df_4h):
    """Get ScalpV2 signals aligned to 5m."""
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
    return df, long_pos, short_pos


def align_4h_to_5m(df_4h, df_5m, columns):
    """Align 4h data to 5m with lookahead prevention."""
    cols = df_4h[columns].copy()
    cols.index = cols.index + pd.Timedelta(hours=4)
    if df_5m.index.dtype != cols.index.dtype:
        cols.index = cols.index.as_unit(df_5m.index.unit)
    return pd.merge_asof(
        df_5m[["close"]], cols,
        left_index=True, right_index=True, direction="backward",
    )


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
    print(f"  HODL: {h_ret:+,.1f}%")

    df, long_pos, short_pos = get_scalp_data(df_5m, df_4h)

    winners = []
    near = []

    def track(label, r, ap, w):
        if ap: winners.append((label, r, w))
        elif w > -5: near.append((label, r, w))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  APPROACH 1: Pure 4h Trend Following (no ScalpV2)")
    print(f"{'='*90}")

    # Build various 4h indicators
    df_4h_c = df_4h.copy()
    for p in [20, 50, 100, 200]:
        df_4h_c[f"ema_{p}"] = ema(df_4h_c["close"], p)
    df_4h_c["rvol"] = df_4h_c["close"].pct_change().rolling(50).std() * np.sqrt(6 * 365.25)

    # Align to 5m
    aligned = align_4h_to_5m(df_4h_c, df,
        ["ema_20", "ema_50", "ema_100", "ema_200", "rvol"])

    ema20 = aligned["ema_20"].ffill().values
    ema50 = aligned["ema_50"].ffill().values
    ema100 = aligned["ema_100"].ffill().values
    ema200 = aligned["ema_200"].ffill().values
    rvol = aligned["rvol"].fillna(0.5).values
    close = df["close"].values

    # ── 1A: Simple EMA crossover ──
    # Long when fast > slow, flat when fast < slow
    for fast_p, slow_p in [(20, 50), (20, 100), (20, 200), (50, 100), (50, 200), (100, 200)]:
        fast = aligned[f"ema_{fast_p}"].ffill().values
        slow = aligned[f"ema_{slow_p}"].ffill().values

        for long_size, short_size in [(0.5, 0.0), (0.5, -0.25), (1.0, 0.0), (1.0, -0.5)]:
            pos = np.where(fast > slow, long_size, short_size).astype(np.float64)

            label = f"EMA({fast_p}/{slow_p}) L={long_size:+.1f} S={short_size:+.1f}"
            r, ap, w = run_test(label, df, pos, h_yb, h_ret)
            track(label, r, ap, w)

    # ── 1B: Trend + Vol Targeting ──
    print(f"\n  ── Trend + Vol Targeting ──")

    for fast_p, slow_p in [(50, 200), (20, 100)]:
        fast = aligned[f"ema_{fast_p}"].ffill().values
        slow = aligned[f"ema_{slow_p}"].ffill().values

        for long_base, short_base in [(0.5, 0.0), (0.5, -0.25), (1.0, 0.0)]:
            raw_pos = np.where(fast > slow, long_base, short_base).astype(np.float64)

            for tv in [0.15, 0.20, 0.30]:
                vol_scale = np.clip(tv / np.maximum(rvol, 0.01), 0.05, 1.5)
                pos = raw_pos * vol_scale

                label = f"EMA({fast_p}/{slow_p})+VT({tv:.0%}) L={long_base:+.1f} S={short_base:+.1f}"
                r, ap, w = run_test(label, df, pos, h_yb, h_ret)
                track(label, r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  APPROACH 2: Dual-EMA Filter on ScalpV2")
    print(f"{'='*90}")

    # Only allow ScalpV2 signals when fast > slow (golden cross)
    # Go cash during death cross
    for fast_p, slow_p in [(50, 200), (20, 100), (20, 200)]:
        fast = aligned[f"ema_{fast_p}"].ffill().values
        slow = aligned[f"ema_{slow_p}"].ffill().values

        golden = fast > slow

        # Only signals during golden cross
        gated_long = long_pos.copy()
        gated_long[~golden] = 0

        # Allow shorts during death cross
        signal_pos = np.where(gated_long != 0, gated_long, short_pos).astype(np.float64)
        is_flat = signal_pos == 0

        for bull_base, bear_base in [(0.5, 0.0), (0.5, -0.25), (0.3, 0.0)]:
            positions = signal_pos.copy()
            positions[is_flat] = np.where(golden[is_flat], bull_base, bear_base)

            label = f"ScalpGated({fast_p}/{slow_p}) bull={bull_base:+.1f} bear={bear_base:+.1f}"
            r, ap, w = run_test(label, df, positions, h_yb, h_ret)
            track(label, r, ap, w)

            # + VT
            for tv in [0.15, 0.20, 0.30]:
                vol_scale = np.clip(tv / np.maximum(rvol, 0.01), 0.05, 1.5)
                vpos = positions * vol_scale
                label = f"ScalpGated({fast_p}/{slow_p})+VT({tv:.0%}) {bull_base:+.1f}/{bear_base:+.1f}"
                r, ap, w = run_test(label, df, vpos, h_yb, h_ret)
                track(label, r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  APPROACH 3: Momentum Scoring (continuous position sizing)")
    print(f"{'='*90}")

    # Position = clip(momentum * scale, -max_short, max_long)
    # momentum = (EMA_fast - EMA_slow) / EMA_slow = normalized trend strength
    for fast_p, slow_p in [(20, 100), (50, 200)]:
        fast = aligned[f"ema_{fast_p}"].ffill().values
        slow = aligned[f"ema_{slow_p}"].ffill().values

        momentum = np.where(slow > 0, (fast - slow) / slow, 0)

        for scale in [5, 10, 20]:
            for max_long, max_short in [(0.5, 0.0), (0.5, 0.25), (1.0, 0.5)]:
                raw_pos = np.clip(momentum * scale, -max_short, max_long)

                label = f"MomScore({fast_p}/{slow_p}) x{scale} [{-max_short:+.1f},{max_long:+.1f}]"
                r, ap, w = run_test(label, df, raw_pos, h_yb, h_ret)
                track(label, r, ap, w)

                # + VT
                for tv in [0.15, 0.20]:
                    vol_scale = np.clip(tv / np.maximum(rvol, 0.01), 0.05, 1.5)
                    pos = raw_pos * vol_scale
                    label = f"MomScore({fast_p}/{slow_p}) x{scale}+VT({tv:.0%})"
                    r, ap, w = run_test(label, df, pos, h_yb, h_ret)
                    track(label, r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  APPROACH 4: Equity DD Brake (non-calendar)")
    print(f"{'='*90}")

    # Instead of annual budget, use rolling equity drawdown brake
    # When equity drops X% from peak, reduce to Y% until equity makes new high

    def apply_dd_brake(df, positions, trip_dd=0.05, brake_scale=0.05, recovery="new_high"):
        """When DD exceeds trip_dd, reduce to brake_scale. Resume at new equity high."""
        price_ret = df["close"].pct_change().fillna(0).values
        n = len(positions)
        filtered = positions.copy()
        equity = np.ones(n)
        peak = np.ones(n)
        braked = False

        for i in range(1, n):
            ret = filtered[i-1] * price_ret[i]
            equity[i] = equity[i-1] * (1 + ret)

            if braked:
                if recovery == "new_high" and equity[i] >= peak[i-1]:
                    braked = False
                    peak[i] = equity[i]
                elif recovery == "half" and equity[i] >= peak[i-1] * (1 - trip_dd / 2):
                    braked = False
                    peak[i] = max(peak[i-1], equity[i])
                else:
                    peak[i] = peak[i-1]
                    filtered[i] = positions[i] * brake_scale
            else:
                peak[i] = max(peak[i-1], equity[i])
                dd = (peak[i] - equity[i]) / peak[i]
                if dd >= trip_dd:
                    braked = True
                    filtered[i] = positions[i] * brake_scale

        return filtered

    # Best bases from prior work
    macro_bull = (ema50 > ema200).astype(float)
    signal_pos = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)
    is_flat = signal_pos == 0

    for bull_base, bear_base in [(0.5, 0.0), (0.5, -0.25)]:
        base_pos = signal_pos.copy()
        base_pos[is_flat] = np.where(macro_bull[is_flat] > 0.5, bull_base, bear_base)

        for tv in [0.15, 0.20]:
            vol_scale = np.clip(tv / np.maximum(rvol, 0.01), 0.05, 1.5)
            vpos = base_pos * vol_scale

            for trip in [0.03, 0.05, 0.08, 0.10]:
                for brake in [0.0, 0.05]:
                    for rec in ["new_high", "half"]:
                        pos = apply_dd_brake(df, vpos, trip_dd=trip, brake_scale=brake, recovery=rec)
                        label = f"VT({tv:.0%})+DDBrake({trip:.0%},{brake:.0%},{rec}) {bear_base:+.1f}"
                        r, ap, w = run_test(label, df, pos, h_yb, h_ret)
                        track(label, r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  APPROACH 5: Pure Trend + ScalpV2 Alpha Overlay")
    print(f"{'='*90}")

    # Base: trend-following position (continuous, vol-targeted)
    # Overlay: ScalpV2 adds/subtracts from base when signal fires
    for fast_p, slow_p in [(50, 200)]:
        fast = aligned[f"ema_{fast_p}"].ffill().values
        slow = aligned[f"ema_{slow_p}"].ffill().values
        trend_bull = fast > slow

        for trend_size in [0.3, 0.5]:
            for alpha_boost in [0.2, 0.3, 0.5]:
                # Base trend position
                trend_pos = np.where(trend_bull, trend_size, 0.0).astype(np.float64)

                # ScalpV2 alpha: add to trend position when signal confirms
                positions = trend_pos.copy()
                long_active = long_pos > 0
                short_active = short_pos < 0

                # In bull trend: longs add alpha, shorts are ignored
                positions[long_active & trend_bull] = trend_size + alpha_boost
                # In bear trend: shorts add alpha, trend is 0 so just use short
                positions[short_active & ~trend_bull] = -alpha_boost

                # Vol target
                for tv in [0.15, 0.20, 0.30]:
                    vol_scale = np.clip(tv / np.maximum(rvol, 0.01), 0.05, 1.5)
                    pos = positions * vol_scale

                    label = f"Trend({fast_p}/{slow_p},{trend_size})+Alpha({alpha_boost})+VT({tv:.0%})"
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
        print(f"  No all-years-positive. Top near misses:")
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
