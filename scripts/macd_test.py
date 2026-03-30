#!/usr/bin/env python3
"""Test MACD strategy standalone and combined with funding carry."""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.macd_strategy import build_macd_signals, build_macd_positions, macd
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.indicators.technical import ema
from src.backtest.engine import run_backtest, yearly_breakdown, _sharpe


def hodl_yearly(df):
    return pd.DataFrame([
        {"year": y, "return_pct": (g["close"].iloc[-1] / g["close"].iloc[0] - 1) * 100}
        for y, g in df.groupby(df.index.year)
    ])


def run_test(label, df, pos, h_ret):
    r = run_backtest(df, pos, leverage=1)
    yb = yearly_breakdown(r)
    worst = min(row["return_pct"] for _, row in yb.iterrows())
    ap = worst > 0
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
    funding = pd.read_parquet("data/BTCUSDT_funding.parquet")
    print(f"  HODL: {h_ret:+,.1f}%")

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  MACD STANDALONE (different params)")
    print(f"{'='*90}")

    for fast, slow, sig in [(12, 26, 9), (8, 21, 5), (6, 13, 5), (16, 36, 9), (12, 26, 5)]:
        for trend_ema in [100, 200]:
            for use_4h in [True, False]:
                el, xl, es, xs, _, _ = build_macd_signals(
                    df_5m, df_4h, fast=fast, slow=slow, signal_period=sig,
                    ema_trend=trend_ema, use_4h_trend=use_4h,
                )
                pos = build_macd_positions(el, xl, es, xs)
                tf = "4h" if use_4h else "5m"
                run_test(f"MACD({fast}/{slow}/{sig}) EMA{trend_ema}({tf})", df_5m, pos, h_ret)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  MACD + DYNAMIC BASELINE (like ScalpV2 ensemble)")
    print(f"{'='*90}")

    # Get macro alignment
    df_4h_c = df_4h.copy()
    df_4h_c["me"] = ema(df_4h_c["close"], 200)
    df_4h_c["mb"] = (df_4h_c["close"] > df_4h_c["me"]).astype(float)
    df_4h_c["rv"] = df_4h_c["close"].pct_change().rolling(50).std() * np.sqrt(6 * 365.25)
    c = df_4h_c[["mb", "rv"]].copy()
    c.index += pd.Timedelta(hours=4)
    if df_5m.index.dtype != c.index.dtype:
        c.index = c.index.as_unit(df_5m.index.unit)
    al = pd.merge_asof(df_5m[["close"]], c, left_index=True, right_index=True, direction="backward")
    mb = al["mb"].fillna(0).values
    rv = al["rv"].fillna(0.5).values

    for fast, slow, sig in [(12, 26, 9), (8, 21, 5), (6, 13, 5)]:
        el, xl, es, xs, macd_line, sig_line = build_macd_signals(
            df_5m, df_4h, fast=fast, slow=slow, signal_period=sig,
            ema_trend=200, use_4h_trend=True,
        )
        pos = build_macd_positions(el, xl, es, xs).astype(np.float64)

        # Add dynamic baseline when flat
        flat = pos == 0
        pos[flat] = np.where(mb[flat] > 0.5, 0.50, -0.25)

        run_test(f"MACD({fast}/{slow}/{sig})+Baseline", df_5m, pos, h_ret)

        # + VT
        for vt_target in [0.20, 0.25, 0.30]:
            vpos = pos * np.clip(vt_target / np.maximum(rv, 0.01), 0.05, 1.5)
            run_test(f"MACD({fast}/{slow}/{sig})+BL+VT({vt_target:.0%})", df_5m, vpos, h_ret)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  MACD + FUNDING CARRY (the combo that matters)")
    print(f"{'='*90}")

    fund_bar = funding["rate"].reindex(df_5m.index, method="ffill").fillna(0).values / 96.0
    pr = df_5m["close"].pct_change().fillna(0).values
    n = len(df_5m)
    years = df_5m.index.year.values

    best_configs = []

    for fast, slow, sig in [(12, 26, 9), (8, 21, 5), (6, 13, 5)]:
        el, xl, es, xs, macd_line, sig_line = build_macd_signals(
            df_5m, df_4h, fast=fast, slow=slow, signal_period=sig,
            ema_trend=200, use_4h_trend=True,
        )
        raw_pos = build_macd_positions(el, xl, es, xs).astype(np.float64)

        for bl_long in [0.3, 0.4, 0.5]:
            for bl_short in [0.15, 0.20, 0.25]:
                # Build directional with MTF-like baseline from MACD itself
                pos = raw_pos.copy()
                flat = pos == 0
                # Use normalized MACD histogram as continuous baseline
                hist = (macd_line - sig_line).values
                hist_norm = hist / np.maximum(np.abs(hist).rolling(500).max().values if hasattr(hist, 'rolling') else pd.Series(hist).rolling(500).max().values, 0.001)
                baseline = np.where(hist_norm > 0,
                                    np.clip(hist_norm, 0, 1) * bl_long,
                                    np.clip(hist_norm, -1, 0) * bl_short)
                pos[flat] = baseline[flat]

                for vt in [0.20, 0.25]:
                    dir_pos = pos * np.clip(vt / np.maximum(rv, 0.01), 0.05, 1.5)

                    # Ramp
                    mo = df_5m.index.month.values
                    cy, sm = years[0], mo[0]
                    for i in range(n):
                        if years[i] != cy: cy, sm = years[i], mo[i]
                        mi = mo[i] - sm
                        if mi < 0: mi += 12
                        if mi < 1: dir_pos[i] *= 0.25 + 0.75 * mi

                    # Directional returns
                    dr = np.roll(dir_pos, 1) * pr
                    dr[0] = 0
                    dc = np.abs(np.diff(dir_pos, prepend=0)) * 0.0005
                    dn = dr - dc

                    for da in [0.25, 0.30, 0.35, 0.40]:
                        fa = 1 - da
                        for dl in [1, 2, 3, 4]:
                            for ab in [0.03, 0.04, 0.05, 0.06, 0.08]:
                                # Combined with all_funding after trip
                                comb = np.zeros(n)
                                ae, cy2, blown = 1.0, years[0], False
                                for i in range(n):
                                    if i > 0 and years[i] != cy2:
                                        cy2, ae, blown = years[i], 1.0, False
                                    if blown:
                                        if mb[i] > 0.5:
                                            blown = False
                                            comb[i] = da * dn[i] * dl + fa * fund_bar[i]
                                        else:
                                            comb[i] = fund_bar[i]
                                    else:
                                        comb[i] = da * dn[i] * dl + fa * fund_bar[i]
                                    if i > 0:
                                        ae *= (1 + comb[i])
                                        if not blown and (1 - ae) >= ab:
                                            blown = True

                                eq = np.cumprod(1 + comb) * 10000
                                tot = (eq[-1] / 10000 - 1) * 100

                                yl = {}
                                for y in np.unique(years):
                                    m = years == y
                                    yl[int(y)] = (np.cumprod(1 + comb[m])[-1] - 1) * 100
                                worst = min(yl.values())

                                if worst > 0 and tot > h_ret:
                                    sh = float(np.mean(comb) / max(np.std(comb), 1e-12) * np.sqrt(288 * 365.25))
                                    dd = float(np.min((eq - np.maximum.accumulate(eq)) / np.maximum.accumulate(eq)) * 100)
                                    best_configs.append({
                                        "f": fast, "s": slow, "sig": sig,
                                        "bl": bl_long, "bs": bl_short, "vt": vt,
                                        "da": da, "dl": dl, "ab": ab,
                                        "tot": tot, "sh": sh, "dd": dd,
                                        "worst": worst, "yl": yl,
                                    })

    print(f"\n  Tested MACD+Funding combos. Winners beating HODL with all years positive: {len(best_configs)}")

    if best_configs:
        best_configs.sort(key=lambda x: x["sh"], reverse=True)
        print(f"\n  ── Top 20 by Sharpe ──")
        for i, w in enumerate(best_configs[:20]):
            yp = " ".join(f"{yr}:{ret:>+5.1f}%" for yr, ret in sorted(w["yl"].items()))
            print(f"\n  #{i+1} MACD({w['f']}/{w['s']}/{w['sig']}) bL={w['bl']} bS={w['bs']} VT={w['vt']}")
            print(f"     D={w['da']:.0%}x{w['dl']} AB={w['ab']:.0%}")
            print(f"     {w['tot']:>+8.1f}%  Sh={w['sh']:.2f}  DD={w['dd']:.1f}%")
            print(f"     {yp}")

        print(f"\n  ── Top 5 by Total Return ──")
        by_tot = sorted(best_configs, key=lambda x: x["tot"], reverse=True)
        for i, w in enumerate(by_tot[:5]):
            yp = " ".join(f"{yr}:{ret:>+5.1f}%" for yr, ret in sorted(w["yl"].items()))
            print(f"  #{i+1} {w['tot']:>+8.1f}% Sh={w['sh']:.2f} DD={w['dd']:.1f}% "
                  f"MACD({w['f']}/{w['s']}/{w['sig']}) D={w['da']:.0%}x{w['dl']} AB={w['ab']:.0%}")
            print(f"     {yp}")

    # ═══════════════════════════════════════════════════════════
    # Compare MACD vs ScalpV2 as directional engine
    print(f"\n{'='*90}")
    print(f"  HEAD-TO-HEAD: MACD vs ScalpV2 (same risk overlay)")
    print(f"{'='*90}")

    # ScalpV2 best config from earlier (for comparison)
    LP = ScalpV2Params(ema_pullback=63, rsi_period=28, rsi_threshold=30, ema_fast=63, ema_slow=300, confluence_threshold=6)
    SP = ScalpV2Params(ema_pullback=100, rsi_period=32, rsi_threshold=25, ema_fast=20, ema_slow=100, confluence_threshold=8)
    ls = ScalpV2(params=LP); dl = ls.prepare_data(df_5m, df_4h)
    el2, xl2, _, _ = ls.generate_signals(dl)
    ss2 = ScalpV2(params=SP); ds2 = ss2.prepare_data(df_5m, df_4h)
    _, _, es2, xs2 = ss2.generate_signals(ds2)
    v = dl["adx_4h"].notna() & dl["rsi"].notna() & ds2["rsi"].notna()
    # ScalpV2 trades count
    sp_l = build_positions(el2[v].values, xl2[v].values, np.zeros(v.sum(), dtype=bool), np.zeros(v.sum(), dtype=bool))
    sp_s = build_positions(np.zeros(v.sum(), dtype=bool), np.zeros(v.sum(), dtype=bool), es2[v].values, xs2[v].values)
    scalp_trades = ((sp_l != 0) | (sp_s != 0)).sum()

    # MACD trades count (best params)
    el3, xl3, es3, xs3, _, _ = build_macd_signals(df_5m, df_4h, 12, 26, 9, 200, True)
    macd_pos = build_macd_positions(el3, xl3, es3, xs3)
    macd_trades = (macd_pos != 0).sum()

    print(f"\n  ScalpV2: {scalp_trades:,} bars in position")
    print(f"  MACD:   {macd_trades:,} bars in position")
    print(f"  MACD fires {'more' if macd_trades > scalp_trades else 'fewer'} signals")

    print()


if __name__ == "__main__":
    main()
