#!/usr/bin/env python3
"""Multi-strategy ensemble: combine uncorrelated alpha sources.

Research shows blending momentum + mean reversion gives Sharpe 1.7+
because they profit in different regimes and have low correlation.

Approach:
1. Run each signal source independently
2. Score each bar by combining signals
3. Size positions by conviction (more signals agree → larger size)
4. Apply risk overlay (VT + annual budget)
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.strategy.multi_signal import (
    build_bb_squeeze_signals,
    build_vwap_reversion_signals,
    build_mtf_momentum_score,
    build_rsi_divergence_signals,
)
from src.indicators.technical import ema, rsi
from src.backtest.engine import run_backtest, yearly_breakdown


LONG_PARAMS = ScalpV2Params(
    ema_pullback=63, rsi_period=28, rsi_threshold=30,
    ema_fast=63, ema_slow=300, confluence_threshold=6,
)
SHORT_PARAMS = ScalpV2Params(
    ema_pullback=100, rsi_period=32, rsi_threshold=25,
    ema_fast=20, ema_slow=100, confluence_threshold=8,
)


def get_scalp_positions(df_5m, df_4h):
    """Get ScalpV2 signal positions."""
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
    return df, long_pos, short_pos


def build_signal_position(entry_l, exit_l, entry_s, exit_s, n):
    """Build position array from entry/exit signals."""
    pos = np.zeros(n, dtype=np.float64)
    state = 0
    for i in range(n):
        el = bool(entry_l.iloc[i]) if hasattr(entry_l, 'iloc') else bool(entry_l[i])
        xl = bool(exit_l.iloc[i]) if hasattr(exit_l, 'iloc') else bool(exit_l[i])
        es = bool(entry_s.iloc[i]) if hasattr(entry_s, 'iloc') else bool(entry_s[i])
        xs = bool(exit_s.iloc[i]) if hasattr(exit_s, 'iloc') else bool(exit_s[i])

        if state == 1:
            if xl:
                state = 0
            else:
                pos[i] = 1
        elif state == -1:
            if xs:
                state = 0
            else:
                pos[i] = -1
        else:
            if el:
                state = 1
                pos[i] = 1
            elif es:
                state = -1
                pos[i] = -1
    return pos


def apply_vol_targeting(positions, rvol, target_vol=0.25, max_lev=1.5):
    vol_scale = np.clip(target_vol / np.maximum(rvol, 0.01), 0.05, max_lev)
    return positions * vol_scale


def apply_rampup(df, positions):
    months = df.index.month.values
    years = df.index.year.values
    f = positions.copy()
    cy = years[0]
    sm = months[0]
    for i in range(len(f)):
        if years[i] != cy:
            cy = years[i]
            sm = months[i]
        mi = months[i] - sm
        if mi < 0: mi += 12
        if mi < 1:
            f[i] = positions[i] * (0.25 + 0.75 * mi)
    return f


def apply_annual_budget(df, positions, macro_bull, max_loss=0.08, residual=0.05):
    price_ret = df["close"].pct_change().fillna(0).values
    n = len(positions)
    f = positions.copy()
    years = df.index.year.values
    ae = 1.0
    cy = years[0]
    blown = False
    for i in range(1, n):
        if years[i] != cy:
            cy = years[i]; ae = 1.0; blown = False
        if blown:
            f[i] = positions[i] * residual
            ret = f[i-1] * price_ret[i]
            ae *= (1 + ret)
            if macro_bull[i] > 0.5:
                blown = False
        else:
            ret = f[i-1] * price_ret[i]
            ae *= (1 + ret)
            if (1 - ae) >= max_loss:
                blown = True
                f[i] = positions[i] * residual
    return f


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

    # ── Get ScalpV2 signals ──
    print("Building ScalpV2 signals...")
    df, scalp_long, scalp_short = get_scalp_positions(df_5m, df_4h)
    scalp_pos = np.where(scalp_long != 0, scalp_long, scalp_short).astype(np.float64)

    # ── Macro ──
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

    # ── Build new signals on df (already aligned to valid range) ──
    print("Building BB Squeeze signals...")
    bb_el, bb_xl, bb_es, bb_xs = build_bb_squeeze_signals(df, bb_period=20, bb_std=2.0, kc_period=20, kc_mult=1.5)
    bb_pos = build_signal_position(bb_el, bb_xl, bb_es, bb_xs, len(df))

    print("Building VWAP Reversion signals...")
    vwap_el, vwap_xl, vwap_es, vwap_xs = build_vwap_reversion_signals(df, session_bars=288, entry_std=2.0, exit_std=0.5)
    vwap_pos = build_signal_position(vwap_el, vwap_xl, vwap_es, vwap_xs, len(df))

    print("Building MTF Momentum score...")
    mtf_score = build_mtf_momentum_score(df, df_4h, fast_period=12, slow_period=26)

    print("Building RSI Divergence signals...")
    div_el, div_xl, div_es, div_xs = build_rsi_divergence_signals(df, rsi_period=14, lookback=50)
    div_pos = build_signal_position(div_el, div_xl, div_es, div_xs, len(df))

    winners = []

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  INDIVIDUAL SIGNAL PERFORMANCE")
    print(f"{'='*90}")

    # Test each signal source alone with dynamic baseline
    for name, sig_pos in [("ScalpV2", scalp_pos), ("BB Squeeze", bb_pos),
                           ("VWAP Reversion", vwap_pos), ("RSI Divergence", div_pos)]:
        positions = sig_pos.copy()
        flat = positions == 0
        positions[flat] = np.where(macro_bull[flat] > 0.5, 0.50, -0.25)
        r, ap, w = run_test(f"{name} (standalone + baseline)", df, positions, h_yb, h_ret)

    # MTF as continuous position
    mtf_pos = np.clip(mtf_score * 0.5, -0.5, 0.5)
    r, ap, w = run_test("MTF Momentum (continuous)", df, mtf_pos, h_yb, h_ret)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  SIGNAL CORRELATION ANALYSIS")
    print(f"{'='*90}")

    signals_df = pd.DataFrame({
        "scalp": scalp_pos, "bb": bb_pos, "vwap": vwap_pos,
        "div": div_pos, "mtf": np.sign(mtf_score),
    }, index=df.index)
    corr = signals_df.corr()
    print("\n  Signal correlation matrix:")
    print(corr.round(2).to_string(index=True))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  CONVICTION-WEIGHTED ENSEMBLE")
    print(f"{'='*90}")

    # Combine signals: more agreement → larger position
    # Each signal votes +1 (long), -1 (short), or 0 (flat)
    # Position = weighted sum / max_weight, clipped to [-1, 1]

    for scalp_w, bb_w, vwap_w, mtf_w, div_w in [
        (1.0, 0.5, 0.5, 0.5, 0.3),   # ScalpV2 dominant
        (0.5, 0.5, 0.5, 0.5, 0.5),   # Equal weight
        (1.0, 1.0, 1.0, 1.0, 0.5),   # Full conviction
        (1.0, 0.3, 0.7, 0.7, 0.3),   # Momentum heavy
        (0.5, 0.7, 1.0, 0.3, 0.5),   # Mean reversion heavy
    ]:
        weights = np.array([scalp_w, bb_w, vwap_w, mtf_w, div_w])
        weight_sum = weights.sum()

        raw_score = (
            scalp_w * scalp_pos +
            bb_w * bb_pos +
            vwap_w * np.sign(vwap_pos) +  # binary direction
            mtf_w * np.clip(mtf_score, -1, 1) +
            div_w * div_pos
        ) / weight_sum

        # Position = clipped score
        combo_pos = np.clip(raw_score, -1, 1)

        # Apply dynamic baseline when flat (score near 0)
        near_zero = np.abs(combo_pos) < 0.1
        combo_pos[near_zero] = np.where(macro_bull[near_zero] > 0.5, 0.30, -0.15)

        label = f"Combo w=[{scalp_w},{bb_w},{vwap_w},{mtf_w},{div_w}]"
        r, ap, w = run_test(label, df, combo_pos, h_yb, h_ret)
        if ap: winners.append((label, r, w))

        # + Risk overlay
        vt_pos = apply_vol_targeting(combo_pos, rvol, target_vol=0.25)
        ramp_pos = apply_rampup(df, vt_pos)
        ab_pos = apply_annual_budget(df, ramp_pos, macro_bull, max_loss=0.08, residual=0.05)
        r2, ap2, w2 = run_test(f"{label} +VT+Ramp+AB", df, ab_pos, h_yb, h_ret)
        if ap2: winners.append((f"{label} +risk", r2, w2))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  REGIME-SWITCHED ENSEMBLE")
    print(f"{'='*90}")

    # Use MTF score to determine regime, then pick strategy
    # High momentum → ScalpV2 (trend following)
    # Low momentum → VWAP reversion (mean reversion)
    # Squeeze detected → BB breakout

    for mom_thresh in [0.2, 0.3, 0.4]:
        regime_pos = np.zeros(len(df), dtype=np.float64)

        high_mom = np.abs(mtf_score) > mom_thresh
        low_mom = np.abs(mtf_score) <= mom_thresh
        squeeze = bb_pos != 0  # BB squeeze fired

        # High momentum: use ScalpV2
        regime_pos[high_mom] = scalp_pos[high_mom]
        # Low momentum: use VWAP reversion
        regime_pos[low_mom] = vwap_pos[low_mom] * 0.5  # half-size for MR
        # Override: BB squeeze breakout when detected
        regime_pos[squeeze] = bb_pos[squeeze]

        # Baseline when flat
        flat = regime_pos == 0
        regime_pos[flat] = np.where(macro_bull[flat] > 0.5, 0.40, -0.20)

        r, ap, w = run_test(f"RegimeSwitch(mom>{mom_thresh})", df, regime_pos, h_yb, h_ret)
        if ap: winners.append((f"RS({mom_thresh})", r, w))

        # + Risk overlay
        vt_pos = apply_vol_targeting(regime_pos, rvol, target_vol=0.25)
        ramp_pos = apply_rampup(df, vt_pos)
        ab_pos = apply_annual_budget(df, ramp_pos, macro_bull, max_loss=0.08, residual=0.05)
        r2, ap2, w2 = run_test(f"RegimeSwitch(mom>{mom_thresh}) +VT+Ramp+AB", df, ab_pos, h_yb, h_ret)
        if ap2: winners.append((f"RS({mom_thresh})+risk", r2, w2))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  MTF MOMENTUM AS PRIMARY + SIGNAL CONFIRMATION")
    print(f"{'='*90}")

    # Use MTF momentum as the base position, boost when other signals confirm
    for base_scale in [0.3, 0.4, 0.5]:
        for boost in [0.2, 0.3, 0.5]:
            mtf_base = np.clip(mtf_score, -1, 1) * base_scale

            # Boost when ScalpV2 or BB confirms direction
            long_confirm = (scalp_pos > 0) | (bb_pos > 0)
            short_confirm = (scalp_pos < 0) | (bb_pos < 0)
            mtf_boosted = mtf_base.copy()
            mtf_boosted[long_confirm & (mtf_base > 0)] += boost
            mtf_boosted[short_confirm & (mtf_base < 0)] -= boost
            mtf_boosted = np.clip(mtf_boosted, -1, 1)

            # Risk overlay
            vt_pos = apply_vol_targeting(mtf_boosted, rvol, target_vol=0.25)
            ramp_pos = apply_rampup(df, vt_pos)
            ab_pos = apply_annual_budget(df, ramp_pos, macro_bull, max_loss=0.08, residual=0.05)

            r, ap, w = run_test(f"MTF({base_scale})+Confirm({boost})+Risk", df, ab_pos, h_yb, h_ret)
            if ap: winners.append((f"MTF+C({base_scale},{boost})", r, w))

    # ═══════════════════════════════════════════════════════════
    print(f"\n\n{'='*90}")
    if winners:
        print(f"  ★ ALL-YEARS-POSITIVE ({len(winners)}) ★")
    else:
        print(f"  BEST RESULTS (sorted by Sharpe)")
    print(f"{'='*90}")

    print()


if __name__ == "__main__":
    main()
