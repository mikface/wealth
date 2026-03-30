#!/usr/bin/env python3
"""Iterate until all-years-positive with smooth equity curve.

Starting point: ScalpGated(mtf>0.1)+MtfBase(0.3) = +242%, Sh=1.26, DD=-16%
Blockers: 2022=-6.7%, and some configs have 2025 slightly negative.

Strategy:
1. Fine-grid the MTF gate threshold and baseline scale
2. Tune VT target, AB threshold, ramp params
3. Try asymmetric long/short MTF baseline (BTC has upward bias)
4. Add graduated short after AB trip (from rethink_2022)
5. Combine everything in massive grid search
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


def get_data(df_5m, df_4h):
    ls = ScalpV2(params=LONG_PARAMS)
    dl = ls.prepare_data(df_5m, df_4h)
    el, xl, _, _ = ls.generate_signals(dl)
    ss = ScalpV2(params=SHORT_PARAMS)
    ds = ss.prepare_data(df_5m, df_4h)
    _, _, es, xs = ss.generate_signals(ds)
    valid = dl["adx_4h"].notna() & dl["rsi"].notna() & ds["rsi"].notna()
    df = dl[valid].copy()
    lp = build_positions(el[valid].values, xl[valid].values, np.zeros(valid.sum(), dtype=bool), np.zeros(valid.sum(), dtype=bool))
    sp = build_positions(np.zeros(valid.sum(), dtype=bool), np.zeros(valid.sum(), dtype=bool), es[valid].values, xs[valid].values)
    scalp = np.where(lp != 0, lp, sp).astype(np.float64)

    df_4h_c = df_4h.copy()
    df_4h_c["me"] = ema(df_4h_c["close"], 200)
    df_4h_c["mb"] = (df_4h_c["close"] > df_4h_c["me"]).astype(float)
    df_4h_c["rv"] = df_4h_c["close"].pct_change().rolling(50).std() * np.sqrt(6 * 365.25)
    c = df_4h_c[["mb", "rv"]].copy()
    c.index = c.index + pd.Timedelta(hours=4)
    if df.index.dtype != c.index.dtype:
        c.index = c.index.as_unit(df.index.unit)
    a = pd.merge_asof(df[["close"]], c, left_index=True, right_index=True, direction="backward")
    mb = a["mb"].fillna(0).values
    rv = a["rv"].fillna(0.5).values
    return df, scalp, mb, rv


def build_strategy(df, scalp, mtf, macro_bull, rvol,
                    mtf_gate=0.1, base_long_scale=0.3, base_short_scale=0.3,
                    vt_target=0.25, ramp_months=1, ramp_start=0.25,
                    ab_max_loss=0.08, ab_residual=0.05,
                    post_trip_short=0.0, short_ramp_days=0):
    """Full strategy pipeline."""
    n = len(df)

    # 1. Gate ScalpV2 signals by MTF
    gated = scalp.copy()
    gated[(scalp > 0) & (mtf < mtf_gate)] = 0
    gated[(scalp < 0) & (mtf > -mtf_gate)] = 0

    # 2. MTF baseline when flat
    flat = gated == 0
    baseline = np.where(mtf > 0,
                        np.clip(mtf, 0, 1) * base_long_scale,
                        np.clip(mtf, -1, 0) * base_short_scale)
    pos = gated.astype(np.float64)
    pos[flat] = baseline[flat]

    # 3. Vol targeting
    vs = np.clip(vt_target / np.maximum(rvol, 0.01), 0.05, 1.5)
    pos = pos * vs

    # 4. Ramp-up
    months, years = df.index.month.values, df.index.year.values
    cy, sm = years[0], months[0]
    for i in range(len(pos)):
        if years[i] != cy:
            cy, sm = years[i], months[i]
        mi = months[i] - sm
        if mi < 0: mi += 12
        if mi < ramp_months:
            pos[i] *= ramp_start + (1.0 - ramp_start) * (mi / ramp_months)

    # 5. Annual budget with macro recovery + optional graduated short after trip
    pr = df["close"].pct_change().fillna(0).values
    ae, cy2, blown, trip_bar = 1.0, years[0], False, 0
    for i in range(1, n):
        if years[i] != cy2:
            cy2, ae, blown = years[i], 1.0, False
        if blown:
            if macro_bull[i] > 0.5:
                blown = False  # resume on bull
            else:
                if post_trip_short != 0 and short_ramp_days > 0:
                    days = (i - trip_bar) / 288
                    ramp_pct = min(1.0, days / short_ramp_days)
                    pos[i] = post_trip_short * ramp_pct
                else:
                    pos[i] = pos[i] * ab_residual if ab_residual > 0 else 0.0
            ae *= (1 + pos[i - 1] * pr[i])
        else:
            ae *= (1 + pos[i - 1] * pr[i])
            if (1 - ae) >= ab_max_loss:
                blown = True
                trip_bar = i
                if macro_bull[i] > 0.5:
                    pos[i] *= ab_residual
                elif post_trip_short != 0:
                    pos[i] = post_trip_short * (1.0 / max(short_ramp_days, 1) if short_ramp_days > 0 else 1.0)
                else:
                    pos[i] *= ab_residual

    return pos


def main():
    print("Loading data...")
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")
    h_ret = (df_5m["close"].iloc[-1] / df_5m["close"].iloc[0] - 1) * 100
    h_yb = pd.DataFrame([
        {"year": y, "return_pct": (g["close"].iloc[-1] / g["close"].iloc[0] - 1) * 100}
        for y, g in df_5m.groupby(df_5m.index.year)
    ])

    df, scalp, mb, rv = get_data(df_5m, df_4h)

    # Pre-compute MTF scores for different params
    print("Computing MTF scores...")
    mtf_cache = {}
    for fast, slow in [(8, 21), (12, 26), (12, 34), (16, 34)]:
        mtf_cache[(fast, slow)] = build_mtf_momentum_score(df, df_4h, fast, slow)

    winners = []
    tested = 0
    best_worst = -999

    print("Starting grid search...")

    # Massive grid
    for fast, slow in [(8, 21), (12, 26), (12, 34), (16, 34)]:
        mtf = mtf_cache[(fast, slow)]
        for mtf_gate in [0.05, 0.10, 0.15, 0.20]:
            for bl_scale in [0.25, 0.30, 0.35, 0.40]:
                for bs_scale in [0.15, 0.20, 0.25, 0.30]:
                    for vt in [0.20, 0.25, 0.30]:
                        for ab_loss in [0.05, 0.08, 0.10]:
                            for ab_res in [0.03, 0.05]:
                                # Without graduated short
                                pos = build_strategy(
                                    df, scalp, mtf, mb, rv,
                                    mtf_gate=mtf_gate,
                                    base_long_scale=bl_scale,
                                    base_short_scale=bs_scale,
                                    vt_target=vt,
                                    ab_max_loss=ab_loss,
                                    ab_residual=ab_res,
                                )
                                r = run_backtest(df, pos, leverage=1)
                                yb = yearly_breakdown(r)
                                worst = min(row["return_pct"] for _, row in yb.iterrows())
                                ap = worst > 0

                                tested += 1

                                if ap:
                                    winners.append({
                                        "fast": fast, "slow": slow,
                                        "gate": mtf_gate, "bl": bl_scale, "bs": bs_scale,
                                        "vt": vt, "ab": ab_loss, "res": ab_res,
                                        "pts": 0, "srd": 0,
                                        "total": r.total_return_pct,
                                        "sharpe": r.sharpe,
                                        "dd": r.max_drawdown_pct,
                                        "worst": worst,
                                        "yearly": {int(row["year"]): round(row["return_pct"], 1)
                                                   for _, row in yb.iterrows()},
                                    })

                                if worst > best_worst:
                                    best_worst = worst

                                # With graduated short after trip
                                for pts in [-0.10, -0.15, -0.20]:
                                    for srd in [30, 60, 90]:
                                        pos2 = build_strategy(
                                            df, scalp, mtf, mb, rv,
                                            mtf_gate=mtf_gate,
                                            base_long_scale=bl_scale,
                                            base_short_scale=bs_scale,
                                            vt_target=vt,
                                            ab_max_loss=ab_loss,
                                            ab_residual=ab_res,
                                            post_trip_short=pts,
                                            short_ramp_days=srd,
                                        )
                                        r2 = run_backtest(df, pos2, leverage=1)
                                        yb2 = yearly_breakdown(r2)
                                        worst2 = min(row["return_pct"] for _, row in yb2.iterrows())

                                        tested += 1

                                        if worst2 > 0:
                                            winners.append({
                                                "fast": fast, "slow": slow,
                                                "gate": mtf_gate, "bl": bl_scale, "bs": bs_scale,
                                                "vt": vt, "ab": ab_loss, "res": ab_res,
                                                "pts": pts, "srd": srd,
                                                "total": r2.total_return_pct,
                                                "sharpe": r2.sharpe,
                                                "dd": r2.max_drawdown_pct,
                                                "worst": worst2,
                                                "yearly": {int(row["year"]): round(row["return_pct"], 1)
                                                           for _, row in yb2.iterrows()},
                                            })

                                        if worst2 > best_worst:
                                            best_worst = worst2

                                if tested % 5000 == 0:
                                    print(f"  {tested:,} tested | {len(winners)} winners | best_worst={best_worst:+.1f}%")

    print(f"\n  Total tested: {tested:,}")
    print(f"\n{'='*90}")

    if winners:
        print(f"  ★ ALL-YEARS-POSITIVE: {len(winners)} CONFIGURATIONS ★")
        print(f"{'='*90}")
        winners.sort(key=lambda x: x["sharpe"], reverse=True)
        for i, w in enumerate(winners[:30]):
            yp = "  ".join(f"{yr}:{ret:>+5.1f}%" for yr, ret in sorted(w["yearly"].items()))
            short_info = f" pts={w['pts']} srd={w['srd']}" if w["pts"] != 0 else ""
            print(f"\n  #{i+1} MTF({w['fast']}/{w['slow']}) gate={w['gate']} "
                  f"bL={w['bl']} bS={w['bs']} VT={w['vt']} AB={w['ab']}{short_info}")
            print(f"     {w['total']:>+8.1f}%  Sh={w['sharpe']:.2f}  DD={w['dd']:.1f}%  worst={w['worst']:+.1f}%")
            print(f"     {yp}")
    else:
        print(f"  No all-years-positive. Best worst year: {best_worst:+.1f}%")
        print(f"{'='*90}")

    print()


if __name__ == "__main__":
    main()
