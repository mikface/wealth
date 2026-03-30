#!/usr/bin/env python3
"""Iterate for all-years-positive — reduced grid, print progress."""

import sys, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.strategy.multi_signal import build_mtf_momentum_score
from src.indicators.technical import ema
from src.backtest.engine import run_backtest, yearly_breakdown

LONG_PARAMS = ScalpV2Params(ema_pullback=63, rsi_period=28, rsi_threshold=30, ema_fast=63, ema_slow=300, confluence_threshold=6)
SHORT_PARAMS = ScalpV2Params(ema_pullback=100, rsi_period=32, rsi_threshold=25, ema_fast=20, ema_slow=100, confluence_threshold=8)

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
    c.index += pd.Timedelta(hours=4)
    if df.index.dtype != c.index.dtype: c.index = c.index.as_unit(df.index.unit)
    a = pd.merge_asof(df[["close"]], c, left_index=True, right_index=True, direction="backward")
    return df, scalp, a["mb"].fillna(0).values, a["rv"].fillna(0.5).values

def build_and_test(df, scalp, mtf, mb, rv, p, fee_rate=0.0004, slippage=0.0001):
    """Build strategy from param dict and return (total, sharpe, dd, worst, yearly)."""
    n = len(df)
    g = p.get

    # Gate
    gated = scalp.copy()
    gate = g("gate", 0.1)
    gated[(scalp > 0) & (mtf < gate)] = 0
    gated[(scalp < 0) & (mtf > -gate)] = 0

    # Baseline
    flat = gated == 0
    bl, bs = g("bl", 0.3), g("bs", 0.25)
    baseline = np.where(mtf > 0, np.clip(mtf, 0, 1) * bl, np.clip(mtf, -1, 0) * bs)
    pos = gated.astype(np.float64)
    pos[flat] = baseline[flat]

    # VT
    vt = g("vt", 0.25)
    pos *= np.clip(vt / np.maximum(rv, 0.01), 0.05, 1.5)

    # Ramp
    months, years = df.index.month.values, df.index.year.values
    rm = g("rm", 1)
    rs = g("rs", 0.25)
    cy, sm = years[0], months[0]
    for i in range(n):
        if years[i] != cy: cy, sm = years[i], months[i]
        mi = months[i] - sm
        if mi < 0: mi += 12
        if mi < rm: pos[i] *= rs + (1.0 - rs) * (mi / rm)

    # AB with macro recovery + optional graduated short
    pr = df["close"].pct_change().fillna(0).values
    ab = g("ab", 0.08)
    res = g("res", 0.05)
    pts = g("pts", 0.0)  # post-trip short
    srd = g("srd", 0)    # short ramp days
    ae, cy2, blown, tb = 1.0, years[0], False, 0

    for i in range(1, n):
        if years[i] != cy2: cy2, ae, blown = years[i], 1.0, False
        if blown:
            if mb[i] > 0.5:
                blown = False
            elif pts != 0 and srd > 0:
                days = (i - tb) / 288
                pos[i] = pts * min(1.0, days / srd)
            else:
                pos[i] *= res
            ae *= (1 + pos[i-1] * pr[i])
        else:
            ae *= (1 + pos[i-1] * pr[i])
            if (1 - ae) >= ab:
                blown, tb = True, i
                if mb[i] > 0.5:
                    pos[i] *= res
                elif pts != 0:
                    pos[i] = pts * (min(1.0, 1/288/max(srd, 1)) if srd > 0 else 1.0)
                else:
                    pos[i] *= res

    r = run_backtest(df, pos, leverage=1, fee_rate=fee_rate, slippage=slippage)
    yb = yearly_breakdown(r)
    yearly = {int(row["year"]): round(row["return_pct"], 2) for _, row in yb.iterrows()}
    worst = min(yearly.values())
    return r.total_return_pct, r.sharpe, r.max_drawdown_pct, worst, yearly


def main():
    print("Loading data...", flush=True)
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")
    df, scalp, mb, rv = get_data(df_5m, df_4h)

    print("Computing MTF scores...", flush=True)
    mtf_variants = {}
    for fast, slow in [(8, 21), (12, 26), (12, 34)]:
        mtf_variants[(fast, slow)] = build_mtf_momentum_score(df, df_4h, fast, slow)

    winners = []
    tested = 0
    best_worst = -999
    t0 = time.time()

    # Phase 1: no graduated short, find best base params
    print("\n=== PHASE 1: Base param grid (no graduated short) ===", flush=True)
    phase1_best = []

    for (fast, slow), mtf in mtf_variants.items():
        for gate in [0.05, 0.08, 0.10, 0.12, 0.15, 0.20]:
            for bl in [0.25, 0.30, 0.35, 0.40, 0.45]:
                for bs in [0.10, 0.15, 0.20, 0.25, 0.30]:
                    for vt in [0.20, 0.25, 0.30]:
                        for ab in [0.05, 0.08, 0.10]:
                            for res in [0.03, 0.05]:
                                total, sh, dd, worst, yearly = build_and_test(
                                    df, scalp, mtf, mb, rv,
                                    {"gate": gate, "bl": bl, "bs": bs, "vt": vt, "ab": ab, "res": res}
                                )
                                tested += 1
                                if worst > best_worst: best_worst = worst
                                if worst > 0:
                                    winners.append({"f": fast, "s": slow, "gate": gate, "bl": bl, "bs": bs,
                                                    "vt": vt, "ab": ab, "res": res, "pts": 0, "srd": 0,
                                                    "total": total, "sharpe": sh, "dd": dd, "worst": worst, "yearly": yearly})
                                if worst > -3:
                                    phase1_best.append({"f": fast, "s": slow, "gate": gate, "bl": bl, "bs": bs,
                                                         "vt": vt, "ab": ab, "res": res, "worst": worst, "mtf_key": (fast, slow)})
                                if tested % 2000 == 0:
                                    elapsed = time.time() - t0
                                    print(f"  {tested:,} | {len(winners)} winners | best_worst={best_worst:+.1f}% | {elapsed:.0f}s", flush=True)

    print(f"\n  Phase 1 done: {tested:,} configs, {len(winners)} winners, {len(phase1_best)} near-misses", flush=True)

    # Phase 2: add graduated short to top near-misses
    if not winners and phase1_best:
        print("\n=== PHASE 2: Add graduated short to top near-misses ===", flush=True)
        phase1_best.sort(key=lambda x: x["worst"], reverse=True)
        top = phase1_best[:200]  # top 200 near-misses

        for cfg in top:
            mtf = mtf_variants[cfg["mtf_key"]]
            for pts in [-0.08, -0.10, -0.12, -0.15, -0.20]:
                for srd in [30, 45, 60, 90]:
                    total, sh, dd, worst, yearly = build_and_test(
                        df, scalp, mtf, mb, rv,
                        {"gate": cfg["gate"], "bl": cfg["bl"], "bs": cfg["bs"],
                         "vt": cfg["vt"], "ab": cfg["ab"], "res": cfg["res"],
                         "pts": pts, "srd": srd}
                    )
                    tested += 1
                    if worst > best_worst: best_worst = worst
                    if worst > 0:
                        winners.append({"f": cfg["f"], "s": cfg["s"], "gate": cfg["gate"],
                                        "bl": cfg["bl"], "bs": cfg["bs"], "vt": cfg["vt"],
                                        "ab": cfg["ab"], "res": cfg["res"], "pts": pts, "srd": srd,
                                        "total": total, "sharpe": sh, "dd": dd, "worst": worst, "yearly": yearly})

                    if tested % 2000 == 0:
                        elapsed = time.time() - t0
                        print(f"  {tested:,} | {len(winners)} winners | best_worst={best_worst:+.1f}% | {elapsed:.0f}s", flush=True)

    elapsed = time.time() - t0
    print(f"\n  Total: {tested:,} configs in {elapsed:.0f}s", flush=True)

    print(f"\n{'='*90}")
    if winners:
        print(f"  ★ ALL-YEARS-POSITIVE: {len(winners)} CONFIGURATIONS ★")
        print(f"{'='*90}")
        winners.sort(key=lambda x: x["sharpe"], reverse=True)
        for i, w in enumerate(winners[:30]):
            yp = "  ".join(f"{yr}:{ret:>+5.1f}%" for yr, ret in sorted(w["yearly"].items()))
            si = f" pts={w['pts']} srd={w['srd']}" if w["pts"] != 0 else ""
            print(f"\n  #{i+1} MTF({w['f']}/{w['s']}) gate={w['gate']}"
                  f" bL={w['bl']} bS={w['bs']} VT={w['vt']} AB={w['ab']}{si}")
            print(f"     {w['total']:>+8.1f}%  Sh={w['sharpe']:.2f}  DD={w['dd']:.1f}%  worst={w['worst']:+.1f}%")
            print(f"     {yp}")
    else:
        print(f"  No all-years-positive. Best worst year: {best_worst:+.1f}%")

    print(flush=True)


if __name__ == "__main__":
    main()
