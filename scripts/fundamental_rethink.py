#!/usr/bin/env python3
"""Fundamental rethink: simple trend following at high allocation + funding.

Problem: 70% funding = safe but caps returns at ~140% vs HODL 600%.
Solution: Make directional strategy strong enough to be primary (60-80%).

Approach: KISS — simple 4h trend following, fully invested.
When 4h trend is UP: be LONG (capture bull runs like HODL)
When 4h trend is DOWN: be FLAT or SHORT (avoid 2022)

No VT, no ramp, no AB — just raw trend + funding carry.
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.indicators.technical import ema
from src.backtest.engine import _sharpe


def main():
    print("Loading data...")
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")
    funding = pd.read_parquet("data/BTCUSDT_funding.parquet")

    # Align 4h indicators to 5m
    def align_4h(df_4h, df_5m, col):
        s = df_4h[col].copy()
        s.index = s.index + pd.Timedelta(hours=4)
        if df_5m.index.dtype != s.index.dtype:
            s.index = s.index.as_unit(df_5m.index.unit)
        return pd.merge_asof(
            df_5m[["close"]], s.rename("val"),
            left_index=True, right_index=True, direction="backward"
        )["val"].ffill()

    # Compute 4h EMAs
    for p in [20, 50, 100, 200]:
        df_4h[f"ema{p}"] = ema(df_4h["close"], p)

    # Donchian channels on 4h
    for p in [20, 50, 100]:
        df_4h[f"dc_hi_{p}"] = df_4h["high"].rolling(p).max()
        df_4h[f"dc_lo_{p}"] = df_4h["low"].rolling(p).min()

    df = df_5m.copy()
    n = len(df)
    pr = df["close"].pct_change().fillna(0).values
    years = df.index.year.values
    fb = funding["rate"].reindex(df.index, method="ffill").fillna(0).values / 96.0
    hret = (df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100

    print(f"  HODL: {hret:+,.1f}%\n")

    # Align 4h to 5m
    ema50 = align_4h(df_4h, df, "ema50").values
    ema100 = align_4h(df_4h, df, "ema100").values
    ema200 = align_4h(df_4h, df, "ema200").values

    def yearly(comb):
        yl = {}
        for y in np.unique(years):
            m = years == y
            yl[int(y)] = round((np.cumprod(1 + comb[m])[-1] - 1) * 100, 1)
        return yl

    def metrics(comb):
        eq = np.cumprod(1 + comb) * 10000
        tot = (eq[-1] / 10000 - 1) * 100
        sh = float(np.mean(comb) / max(np.std(comb), 1e-12) * np.sqrt(288 * 365.25))
        dd = float(np.min((eq - np.maximum.accumulate(eq)) / np.maximum.accumulate(eq)) * 100)
        yl = yearly(comb)
        worst = min(yl.values())
        return tot, sh, dd, worst, yl

    def show(label, tot, sh, dd, worst, yl, hret):
        ap = worst > 0
        tag = " ★ALL+★" if ap else ""
        beats = " HODL" if tot > hret else ""
        yp = "  ".join(f"{yr}:{ret:>+6.1f}%" for yr, ret in sorted(yl.items()))
        print(f"  {label}{tag}{beats}")
        print(f"    {tot:>+9.1f}%  Sh={sh:.2f}  DD={dd:.1f}%  worst={worst:+.1f}%")
        print(f"    {yp}\n")
        return ap and tot > hret

    winners = []

    # ═══════════════════════════════════════════════════════════
    print(f"{'='*90}")
    print(f"  SIMPLE TREND FOLLOWING (4h EMA cross → position)")
    print(f"{'='*90}\n")

    # Just follow the 4h EMA trend: long when bullish, flat/short when bearish
    for fast_ema, slow_ema in [(50, 200), (50, 100), (20, 100), (20, 50)]:
        fast = align_4h(df_4h, df, f"ema{fast_ema}").values
        slow = align_4h(df_4h, df, f"ema{slow_ema}").values
        bull = fast > slow

        for long_size in [0.8, 1.0]:
            for short_size in [0.0, -0.15, -0.25]:
                dir_pos = np.where(bull, long_size, short_size)
                dir_ret = np.roll(dir_pos, 1) * pr
                dir_ret[0] = 0
                # Costs only on position changes
                dc = np.abs(np.diff(dir_pos, prepend=0)) * 0.0005
                dir_net = dir_ret - dc

                for da in [0.5, 0.6, 0.7, 0.8, 1.0]:
                    fa = 1 - da
                    comb = da * dir_net + fa * fb
                    tot, sh, dd, worst, yl = metrics(comb)

                    label = f"EMA({fast_ema}/{slow_ema}) L={long_size} S={short_size} D={da:.0%} F={fa:.0%}"
                    if worst > -5 or tot > hret:
                        win = show(label, tot, sh, dd, worst, yl, hret)
                        if win:
                            winners.append({"label": label, "tot": tot, "sh": sh, "dd": dd, "worst": worst, "yl": yl})

    # ═══════════════════════════════════════════════════════════
    print(f"{'='*90}")
    print(f"  TREND + MOMENTUM SIZING (stronger trend → bigger position)")
    print(f"{'='*90}\n")

    for fast_ema, slow_ema in [(50, 200), (20, 100)]:
        fast = align_4h(df_4h, df, f"ema{fast_ema}").values
        slow = align_4h(df_4h, df, f"ema{slow_ema}").values

        # Momentum: normalized distance between EMAs
        mom = (fast - slow) / slow
        # Scale to position: strong up = +1, strong down = -0.3, flat = ~0
        for long_max in [0.8, 1.0, 1.2]:
            for short_max in [0.0, -0.15, -0.25, -0.30]:
                for mom_scale in [10, 15, 20, 30]:
                    dir_pos = np.where(
                        mom > 0,
                        np.clip(mom * mom_scale, 0, 1) * long_max,
                        np.clip(mom * mom_scale, -1, 0) * abs(short_max)
                    )
                    dir_ret = np.roll(dir_pos, 1) * pr
                    dir_ret[0] = 0
                    dc = np.abs(np.diff(dir_pos, prepend=0)) * 0.0005
                    dir_net = dir_ret - dc

                    for da in [0.6, 0.7, 0.8]:
                        fa = 1 - da
                        comb = da * dir_net + fa * fb
                        tot, sh, dd, worst, yl = metrics(comb)

                        label = f"Mom({fast_ema}/{slow_ema}) x{mom_scale} L={long_max} S={short_max} D={da:.0%}"
                        if worst > -5 or tot > hret:
                            win = show(label, tot, sh, dd, worst, yl, hret)
                            if win: winners.append({"label": label, "tot": tot, "sh": sh, "dd": dd, "worst": worst, "yl": yl})

    # ═══════════════════════════════════════════════════════════
    print(f"{'='*90}")
    print(f"  TREND + AB (only switch to pure funding on big drawdown)")
    print(f"{'='*90}\n")

    for fast_ema, slow_ema in [(50, 200), (20, 100)]:
        fast = align_4h(df_4h, df, f"ema{fast_ema}").values
        slow = align_4h(df_4h, df, f"ema{slow_ema}").values
        bull = fast > slow

        for long_size in [0.8, 1.0]:
            for short_size in [0.0, -0.20]:
                dir_pos = np.where(bull, long_size, short_size)
                dir_ret = np.roll(dir_pos, 1) * pr; dir_ret[0] = 0
                dc = np.abs(np.diff(dir_pos, prepend=0)) * 0.0005
                dir_net = dir_ret - dc

                for da in [0.6, 0.7, 0.8]:
                    fa = 1 - da
                    for ab in [0.05, 0.08, 0.10]:
                        comb = np.zeros(n)
                        ae, cy, blown = 1.0, years[0], False
                        for i in range(n):
                            if i > 0 and years[i] != cy: cy, ae, blown = years[i], 1.0, False
                            if blown:
                                comb[i] = fb[i]  # 100% funding
                                ae *= (1 + comb[i])
                                if bull[i]: blown = False
                            else:
                                comb[i] = da * dir_net[i] + fa * fb[i]
                                ae *= (1 + comb[i])
                                if i > 0 and (1 - ae) >= ab: blown = True

                        tot, sh, dd, worst, yl = metrics(comb)
                        label = f"EMA({fast_ema}/{slow_ema}) L={long_size} S={short_size} D={da:.0%} AB={ab:.0%}"
                        if worst > -5 or tot > hret:
                            win = show(label, tot, sh, dd, worst, yl, hret)
                            if win: winners.append({"label": label, "tot": tot, "sh": sh, "dd": dd, "worst": worst, "yl": yl})

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    if winners:
        print(f"  ★ ALL-YEARS-POSITIVE & BEATS HODL: {len(winners)} ★")
        print(f"{'='*90}")
        winners.sort(key=lambda x: x["tot"], reverse=True)
        for i, w in enumerate(winners[:10]):
            yp = "  ".join(f"{yr}:{ret:>+5.1f}%" for yr, ret in sorted(w["yl"].items()))
            print(f"\n  #{i+1} {w['label']}")
            print(f"     {w['tot']:>+8.1f}%  Sh={w['sh']:.2f}  DD={w['dd']:.1f}%")
            print(f"     {yp}")
    else:
        print(f"  No all-years-positive that beats HODL.")
    print()


if __name__ == "__main__":
    main()
