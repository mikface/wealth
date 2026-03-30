#!/usr/bin/env python3
"""MTF Momentum + ScalpV2 blend: use momentum for sizing, ScalpV2 for timing.

Key findings from multi-strategy test:
- Mean reversion signals are destructive on BTC 5m
- MTF Momentum alone: +31.7%, Sh=0.32, DD=-23.8%, 2022:+2.3%!
- ScalpV2 alone: +962%, Sh=0.91, but 2022:-67.6%

Idea: MTF Momentum sets the "how much" (continuous sizing).
ScalpV2 adds alpha through entry timing.
When MTF says "short" and ScalpV2 says "flat" → hold short baseline.
When MTF says "long" and ScalpV2 says "long" → full conviction.
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.strategy.multi_signal import build_mtf_momentum_score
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


def get_all_data(df_5m, df_4h):
    long_strat = ScalpV2(params=LONG_PARAMS)
    df_long = long_strat.prepare_data(df_5m, df_4h)
    el, xl, _, _ = long_strat.generate_signals(df_long)
    short_strat = ScalpV2(params=SHORT_PARAMS)
    df_short = short_strat.prepare_data(df_5m, df_4h)
    _, _, es, xs = short_strat.generate_signals(df_short)

    valid = df_long["adx_4h"].notna() & df_long["rsi"].notna() & df_short["rsi"].notna()
    df = df_long[valid].copy()

    long_pos = build_positions(el[valid].values, xl[valid].values,
                                np.zeros(valid.sum(), dtype=bool), np.zeros(valid.sum(), dtype=bool))
    short_pos = build_positions(np.zeros(valid.sum(), dtype=bool), np.zeros(valid.sum(), dtype=bool),
                                 es[valid].values, xs[valid].values)
    scalp = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)

    # MTF score
    mtf = build_mtf_momentum_score(df, df_4h)

    # Macro + vol
    df_4h_c = df_4h.copy()
    df_4h_c["macro_ema"] = ema(df_4h_c["close"], 200)
    df_4h_c["macro_bull"] = (df_4h_c["close"] > df_4h_c["macro_ema"]).astype(float)
    df_4h_c["rvol"] = df_4h_c["close"].pct_change().rolling(50).std() * np.sqrt(6 * 365.25)
    cols = df_4h_c[["macro_bull", "rvol"]].copy()
    cols.index = cols.index + pd.Timedelta(hours=4)
    if df.index.dtype != cols.index.dtype:
        cols.index = cols.index.as_unit(df.index.unit)
    aligned = pd.merge_asof(df[["close"]], cols, left_index=True, right_index=True, direction="backward")
    macro_bull = aligned["macro_bull"].fillna(0).values
    rvol = aligned["rvol"].fillna(0.5).values

    return df, scalp, mtf, macro_bull, rvol


def apply_rampup(df, positions):
    months, years = df.index.month.values, df.index.year.values
    f = positions.copy()
    cy, sm = years[0], months[0]
    for i in range(len(f)):
        if years[i] != cy: cy, sm = years[i], months[i]
        mi = months[i] - sm
        if mi < 0: mi += 12
        if mi < 1: f[i] *= (0.25 + 0.75 * mi)
    return f


def apply_ab(df, positions, macro_bull, max_loss=0.08, residual=0.05):
    pr = df["close"].pct_change().fillna(0).values
    n = len(positions)
    f = positions.copy()
    yrs = df.index.year.values
    ae, cy, blown = 1.0, yrs[0], False
    for i in range(1, n):
        if yrs[i] != cy: cy, ae, blown = yrs[i], 1.0, False
        if blown:
            f[i] = positions[i] * residual
            ae *= (1 + f[i-1] * pr[i])
            if macro_bull[i] > 0.5: blown = False
        else:
            ae *= (1 + f[i-1] * pr[i])
            if (1 - ae) >= max_loss:
                blown = True
                f[i] = positions[i] * residual
    return f


def hodl_yearly(df):
    return pd.DataFrame([
        {"year": y, "return_pct": (g["close"].iloc[-1] / g["close"].iloc[0] - 1) * 100}
        for y, g in df.groupby(df.index.year)
    ])


def run_test(label, df, pos, h_yb, h_ret):
    r = run_backtest(df, pos, leverage=1)
    yb = yearly_breakdown(r)
    ap = all(row["return_pct"] > 0 for _, row in yb.iterrows())
    w = min(row["return_pct"] for _, row in yb.iterrows())
    tag = " ★ALL+★" if ap else ""
    beats = " HODL" if r.total_return_pct > h_ret else ""
    parts = [f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb.iterrows()]
    print(f"\n  {label}{tag}")
    print(f"    {r.total_return_pct:>+9.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}%"
          f"  Tr={r.num_trades}{beats}")
    print(f"    {'  '.join(parts)}")
    return r, ap, w


def main():
    print("Loading data...")
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")
    h_ret = (df_5m["close"].iloc[-1] / df_5m["close"].iloc[0] - 1) * 100
    h_yb = hodl_yearly(df_5m)
    print(f"  HODL: {h_ret:+,.1f}%")

    df, scalp, mtf, macro_bull, rvol = get_all_data(df_5m, df_4h)
    n = len(df)

    winners = []

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  APPROACH A: MTF as continuous position + ScalpV2 boost")
    print(f"{'='*90}")

    for mtf_scale in [0.3, 0.4, 0.5]:
        for scalp_boost in [0.2, 0.3, 0.5]:
            for short_damp in [0.5, 0.75, 1.0]:
                # MTF sets base position
                base = np.clip(mtf, -1, 1) * mtf_scale
                # Dampen short side (asymmetric — BTC has upward bias)
                base[base < 0] *= short_damp

                # ScalpV2 boosts when it agrees
                pos = base.copy()
                scalp_long = scalp > 0
                scalp_short = scalp < 0
                pos[scalp_long & (base > 0)] += scalp_boost  # confirm long
                pos[scalp_short & (base < 0)] -= scalp_boost  # confirm short
                pos = np.clip(pos, -1, 1)

                # VT
                med_vol = np.median(rvol[rvol > 0])
                vs = np.clip(0.25 / np.maximum(rvol, 0.01), 0.05, 1.5)
                vt_pos = pos * vs

                # Ramp + AB
                ramp_pos = apply_rampup(df, vt_pos)
                ab_pos = apply_ab(df, ramp_pos, macro_bull, 0.08, 0.05)

                label = f"MTF({mtf_scale})+Scalp({scalp_boost})+SD({short_damp})"
                r, ap, w = run_test(label, df, ab_pos, h_yb, h_ret)
                if ap: winners.append((label, r, w))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  APPROACH B: ScalpV2 primary, MTF gates direction")
    print(f"{'='*90}")

    for mtf_gate in [0.0, 0.1, 0.2, 0.3]:
        for baseline_scale in [0.3, 0.4, 0.5]:
            # Only allow ScalpV2 longs when MTF > gate (momentum positive)
            # Only allow ScalpV2 shorts when MTF < -gate
            gated_scalp = scalp.copy()
            gated_scalp[(scalp > 0) & (mtf < mtf_gate)] = 0   # block longs in weak/negative mom
            gated_scalp[(scalp < 0) & (mtf > -mtf_gate)] = 0  # block shorts in strong/positive mom

            # Baseline from MTF
            flat = gated_scalp == 0
            baseline = np.clip(mtf * baseline_scale, -0.4, 0.5)
            pos = gated_scalp.astype(np.float64)
            pos[flat] = baseline[flat]

            # VT
            vs = np.clip(0.25 / np.maximum(rvol, 0.01), 0.05, 1.5)
            vt_pos = pos * vs
            ramp_pos = apply_rampup(df, vt_pos)
            ab_pos = apply_ab(df, ramp_pos, macro_bull, 0.08, 0.05)

            label = f"ScalpGated(mtf>{mtf_gate})+MtfBase({baseline_scale})"
            r, ap, w = run_test(label, df, ab_pos, h_yb, h_ret)
            if ap: winners.append((label, r, w))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  APPROACH C: Adaptive blend (MTF strength determines weight)")
    print(f"{'='*90}")

    for mtf_thresh in [0.2, 0.3, 0.4]:
        for signal_size in [0.5, 0.7, 1.0]:
            for base_size in [0.3, 0.4]:
                # Strong MTF (|score| > thresh): use ScalpV2 at full size
                # Weak MTF: use MTF momentum as position
                strong_mom = np.abs(mtf) > mtf_thresh

                pos = np.zeros(n, dtype=np.float64)
                # Strong momentum: ScalpV2 determines entry, size from signal_size
                pos[strong_mom & (scalp != 0)] = scalp[strong_mom & (scalp != 0)] * signal_size
                # Strong momentum but ScalpV2 flat: MTF-directed baseline
                pos[strong_mom & (scalp == 0)] = np.clip(mtf[strong_mom & (scalp == 0)], -1, 1) * base_size
                # Weak momentum: just MTF baseline (small positions)
                pos[~strong_mom] = np.clip(mtf[~strong_mom], -1, 1) * base_size * 0.5

                # VT
                vs = np.clip(0.25 / np.maximum(rvol, 0.01), 0.05, 1.5)
                vt_pos = pos * vs
                ramp_pos = apply_rampup(df, vt_pos)
                ab_pos = apply_ab(df, ramp_pos, macro_bull, 0.08, 0.05)

                label = f"Adaptive(t={mtf_thresh},sig={signal_size},b={base_size})"
                r, ap, w = run_test(label, df, ab_pos, h_yb, h_ret)
                if ap: winners.append((label, r, w))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  APPROACH D: Pure MTF with asymmetric sizing + tuning")
    print(f"{'='*90}")

    for fast, slow in [(8, 21), (12, 26), (20, 50)]:
        mtf2 = build_mtf_momentum_score(df, df_4h, fast_period=fast, slow_period=slow)
        for long_scale in [0.4, 0.5, 0.6]:
            for short_scale in [0.15, 0.25, 0.35]:
                pos = np.where(mtf2 > 0,
                               np.clip(mtf2, 0, 1) * long_scale,
                               np.clip(mtf2, -1, 0) * short_scale)

                vs = np.clip(0.25 / np.maximum(rvol, 0.01), 0.05, 1.5)
                vt_pos = pos * vs
                ramp_pos = apply_rampup(df, vt_pos)
                ab_pos = apply_ab(df, ramp_pos, macro_bull, 0.08, 0.05)

                label = f"PureMTF({fast}/{slow}) L={long_scale} S={short_scale}"
                r, ap, w = run_test(label, df, ab_pos, h_yb, h_ret)
                if ap: winners.append((label, r, w))

    # ═══════════════════════════════════════════════════════════
    print(f"\n\n{'='*90}")
    if winners:
        print(f"  ★ ALL-YEARS-POSITIVE ({len(winners)}) ★")
        print(f"{'='*90}")
        winners.sort(key=lambda x: x[1].sharpe, reverse=True)
        for label, r, w in winners[:20]:
            yb = yearly_breakdown(r)
            parts = [f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb.iterrows()]
            beats = "HODL" if r.total_return_pct > h_ret else ""
            print(f"\n  {label}")
            print(f"    {r.total_return_pct:>+9.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}%"
                  f"  Tr={r.num_trades} {beats}")
            print(f"    {'  '.join(parts)}")
    else:
        print(f"  No all-years-positive found. See output above.")
    print()


if __name__ == "__main__":
    main()
