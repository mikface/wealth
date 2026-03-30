#!/usr/bin/env python3
"""Find all-years-positive configs at higher leverage.

Key fix: after AB trips, redirect directional capital to funding carry.
Post-trip = 100% funding = always positive (funding is positive every year).
Tighter AB = less loss before switch = easier to recover via funding.
"""

import sys, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.strategy.multi_signal import build_mtf_momentum_score
from src.indicators.technical import ema
from src.backtest.engine import _sharpe


LONG_PARAMS = ScalpV2Params(ema_pullback=63, rsi_period=28, rsi_threshold=30, ema_fast=63, ema_slow=300, confluence_threshold=6)
SHORT_PARAMS = ScalpV2Params(ema_pullback=100, rsi_period=32, rsi_threshold=25, ema_fast=20, ema_slow=100, confluence_threshold=8)


def setup():
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")
    funding = pd.read_parquet("data/BTCUSDT_funding.parquet")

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
    mb = a["mb"].fillna(0).values
    rv = a["rv"].fillna(0.5).values

    fund_bar = funding["rate"].reindex(df.index, method="ffill").fillna(0).values / 96.0
    pr = df["close"].pct_change().fillna(0).values

    return df, scalp, mb, rv, fund_bar, pr


def build_dir_pos(scalp, mtf, mb, rv, gate, bl, bs, vt, n, months, years):
    gated = scalp.copy()
    gated[(scalp > 0) & (mtf < gate)] = 0
    gated[(scalp < 0) & (mtf > -gate)] = 0
    flat = gated == 0
    baseline = np.where(mtf > 0, np.clip(mtf, 0, 1) * bl, np.clip(mtf, -1, 0) * bs)
    pos = gated.astype(np.float64)
    pos[flat] = baseline[flat]
    pos *= np.clip(vt / np.maximum(rv, 0.01), 0.05, 1.5)
    cy, sm = years[0], months[0]
    for i in range(n):
        if years[i] != cy: cy, sm = years[i], months[i]
        mi = months[i] - sm
        if mi < 0: mi += 12
        if mi < 1: pos[i] *= 0.25 + 0.75 * mi
    return pos


def test_config(dir_pos, fund_bar, pr, mb, years, n,
                dir_alloc, fund_alloc, dir_lev, fund_lev,
                ab_thresh, post_trip_mode, margin_cost_ann=0.08):
    """
    post_trip_mode:
      "residual": keep 5% directional + normal funding
      "all_funding": redirect everything to funding
      "short_ramp": graduated short on directional + funding
    """
    margin_per_bar = margin_cost_ann / 365.25 / 288

    # Directional returns
    dir_ret = np.roll(dir_pos, 1) * pr * dir_lev
    dir_ret[0] = 0
    dir_cost = np.abs(np.diff(dir_pos, prepend=0)) * 0.0005 * dir_lev
    dir_net = dir_ret - dir_cost

    # Funding returns
    fund_net = fund_bar * fund_lev - margin_per_bar * max(0, fund_lev - 1)

    # Combined with AB and post-trip behavior
    combined = np.zeros(n)
    ae, cy, blown, tb = 1.0, years[0], False, 0

    for i in range(n):
        if i > 0 and years[i] != cy:
            cy, ae, blown = years[i], 1.0, False

        if blown:
            if mb[i] > 0.5:
                # Resume normal in bull
                blown = False
                combined[i] = dir_alloc * dir_net[i] + fund_alloc * fund_net[i]
            elif post_trip_mode == "all_funding":
                # All capital to funding
                combined[i] = fund_net[i]  # 100% funding
            elif post_trip_mode == "short_ramp":
                days = (i - tb) / 288
                short_scale = min(1.0, days / 60) * (-0.15)
                combined[i] = dir_alloc * short_scale * pr[i] * dir_lev + fund_alloc * fund_net[i]
            else:  # residual
                combined[i] = dir_alloc * dir_net[i] * 0.05 + fund_alloc * fund_net[i]
        else:
            combined[i] = dir_alloc * dir_net[i] + fund_alloc * fund_net[i]

        if i > 0:
            ae *= (1 + combined[i])
            if not blown and (1 - ae) >= ab_thresh:
                blown = True
                tb = i

    # Compute metrics
    eq = np.cumprod(1 + combined) * 10000
    total = (eq[-1] / 10000 - 1) * 100
    yrs_n = (n / 288 / 365.25)
    ann = ((eq[-1] / 10000) ** (1 / yrs_n) - 1) * 100

    yearly = {}
    for year in np.unique(years):
        mask = years == year
        yr_eq = np.cumprod(1 + combined[mask])
        yearly[int(year)] = (yr_eq[-1] - 1) * 100

    worst = min(yearly.values())
    sh = float(np.mean(combined) / max(np.std(combined), 1e-12) * np.sqrt(288 * 365.25))
    dd = float(np.min((eq - np.maximum.accumulate(eq)) / np.maximum.accumulate(eq)) * 100)

    return total, ann, sh, dd, worst, yearly


def main():
    print("Loading data...", flush=True)
    df, scalp, mb, rv, fund_bar, pr = setup()
    n = len(df)
    months = df.index.month.values
    years = df.index.year.values

    print("Computing MTF...", flush=True)
    df_4h = load_ohlcv("BTC/USDT", "4h")
    mtf_cache = {}
    for f, s in [(8, 21), (12, 26)]:
        mtf_cache[(f, s)] = build_mtf_momentum_score(df, df_4h, f, s)

    h_ret = (df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100
    winners = []
    tested = 0
    t0 = time.time()

    print(f"\nHODL: {h_ret:+,.1f}%\n", flush=True)
    print("Grid searching...", flush=True)

    for (mf, ms), mtf in mtf_cache.items():
        for gate in [0.08, 0.10, 0.12, 0.15]:
            for bl in [0.30, 0.35, 0.40]:
                for bs in [0.15, 0.20, 0.25]:
                    for vt in [0.20, 0.25]:
                        dp = build_dir_pos(scalp, mtf, mb, rv, gate, bl, bs, vt, n, months, years)

                        for da in [0.25, 0.30, 0.35, 0.40]:
                            fa = 1.0 - da
                            for dl in [1, 2, 3, 4]:
                                for fl in [1.0, 1.5]:
                                    for ab in [0.02, 0.03, 0.04, 0.05, 0.06, 0.08]:
                                        for mode in ["all_funding", "residual", "short_ramp"]:
                                            total, ann, sh, dd, worst, yearly = test_config(
                                                dp, fund_bar, pr, mb, years, n,
                                                da, fa, dl, fl, ab, mode
                                            )
                                            tested += 1

                                            if worst > 0 and total > h_ret:
                                                winners.append({
                                                    "mf": mf, "ms": ms, "gate": gate,
                                                    "bl": bl, "bs": bs, "vt": vt,
                                                    "da": da, "fa": fa, "dl": dl, "fl": fl,
                                                    "ab": ab, "mode": mode,
                                                    "total": total, "ann": ann,
                                                    "sh": sh, "dd": dd, "worst": worst,
                                                    "yearly": yearly,
                                                })

                                            if tested % 10000 == 0:
                                                el = time.time() - t0
                                                bw = max((w["worst"] for w in winners), default=-999) if winners else worst
                                                print(f"  {tested:,} | {len(winners)} winners beating HODL | {el:.0f}s", flush=True)

    el = time.time() - t0
    print(f"\n  Total: {tested:,} in {el:.0f}s", flush=True)

    print(f"\n{'='*100}")
    if winners:
        print(f"  ★ ALL-YEARS-POSITIVE & BEATS HODL: {len(winners)} ★")
        print(f"{'='*100}")
        winners.sort(key=lambda x: x["sh"], reverse=True)
        for i, w in enumerate(winners[:30]):
            yp = " ".join(f"{yr}:{ret:>+5.1f}%" for yr, ret in sorted(w["yearly"].items()))
            print(f"\n  #{i+1} MTF({w['mf']}/{w['ms']}) g={w['gate']} bL={w['bl']} bS={w['bs']} VT={w['vt']}")
            print(f"     D={w['da']:.0%}x{w['dl']} F={w['fa']:.0%}x{w['fl']:.1f} AB={w['ab']:.0%} mode={w['mode']}")
            print(f"     {w['total']:>+8.1f}%  Ann={w['ann']:>+5.1f}%  Sh={w['sh']:.2f}  DD={w['dd']:.1f}%")
            print(f"     {yp}")

        # Best by total return
        print(f"\n  ── Top 5 by TOTAL RETURN ──")
        by_total = sorted(winners, key=lambda x: x["total"], reverse=True)
        for i, w in enumerate(by_total[:5]):
            yp = " ".join(f"{yr}:{ret:>+5.1f}%" for yr, ret in sorted(w["yearly"].items()))
            print(f"  #{i+1} {w['total']:>+8.1f}% Sh={w['sh']:.2f} DD={w['dd']:.1f}% "
                  f"D={w['da']:.0%}x{w['dl']} F={w['fa']:.0%}x{w['fl']:.1f} AB={w['ab']:.0%} {w['mode']}")
            print(f"     {yp}")
    else:
        print(f"  No configs beat HODL with all-years-positive")

    print(flush=True)


if __name__ == "__main__":
    main()
