#!/usr/bin/env python3
"""Combined strategy: Funding Rate Carry + Directional (MTF-gated ScalpV2).

Two uncorrelated return streams:
1. Funding carry: long spot + short perp = collect ~12% annualized with Sharpe 17
2. Directional: MTF-gated ScalpV2 + dynamic baseline = ~40% ann with Sharpe 1.0-1.3

Allocation sweep: test different splits to find all-years-positive with max Sharpe.
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.strategy.multi_signal import build_mtf_momentum_score
from src.indicators.technical import ema
from src.backtest.engine import run_backtest, yearly_breakdown, _sharpe


LONG_PARAMS = ScalpV2Params(ema_pullback=63, rsi_period=28, rsi_threshold=30, ema_fast=63, ema_slow=300, confluence_threshold=6)
SHORT_PARAMS = ScalpV2Params(ema_pullback=100, rsi_period=32, rsi_threshold=25, ema_fast=20, ema_slow=100, confluence_threshold=8)


def get_directional(df_5m, df_4h):
    """Build the MTF-gated ScalpV2 directional strategy."""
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

    mtf = build_mtf_momentum_score(df, df_4h, fast_period=12, slow_period=26)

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

    return df, scalp, mtf, mb, rv


def build_directional_positions(df, scalp, mtf, mb, rv, gate=0.1, bl=0.3, bs=0.25, vt=0.25):
    """Build directional positions: MTF-gated ScalpV2 + MTF baseline + VT."""
    n = len(df)
    gated = scalp.copy()
    gated[(scalp > 0) & (mtf < gate)] = 0
    gated[(scalp < 0) & (mtf > -gate)] = 0

    flat = gated == 0
    baseline = np.where(mtf > 0, np.clip(mtf, 0, 1) * bl, np.clip(mtf, -1, 0) * bs)
    pos = gated.astype(np.float64)
    pos[flat] = baseline[flat]

    # VT
    pos *= np.clip(vt / np.maximum(rv, 0.01), 0.05, 1.5)

    # Ramp
    months, years = df.index.month.values, df.index.year.values
    cy, sm = years[0], months[0]
    for i in range(n):
        if years[i] != cy: cy, sm = years[i], months[i]
        mi = months[i] - sm
        if mi < 0: mi += 12
        if mi < 1: pos[i] *= 0.25 + 0.75 * mi

    return pos


def get_funding_returns(df_target):
    """Load funding rate data and align to 5m bars."""
    funding = pd.read_parquet(
        str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "BTCUSDT_funding.parquet")
    )

    # Funding rates come every 8h. Spread each rate across the following 8h of 5m bars.
    # Each 5m bar within a funding period gets rate/96 of the funding payment (96 bars per 8h).
    # Or simpler: assign the rate to the funding timestamp, forward-fill, divide by 96.
    funding_aligned = funding["rate"].reindex(df_target.index, method="ffill").fillna(0)

    # Each 5m bar gets 1/96th of the 8h funding rate
    per_bar = funding_aligned / 96.0
    return per_bar.values


def hodl_yearly(df):
    return pd.DataFrame([
        {"year": y, "return_pct": (g["close"].iloc[-1] / g["close"].iloc[0] - 1) * 100}
        for y, g in df.groupby(df.index.year)
    ])


def main():
    print("Loading data...")
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")
    h_ret = (df_5m["close"].iloc[-1] / df_5m["close"].iloc[0] - 1) * 100
    h_yb = hodl_yearly(df_5m)

    df, scalp, mtf, mb, rv = get_directional(df_5m, df_4h)

    # Get funding returns aligned to df
    funding_per_bar = get_funding_returns(df)

    print(f"  Data: {df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')}")
    print(f"  HODL: {h_ret:+,.1f}%")
    print(f"  Avg funding per bar: {funding_per_bar.mean()*100:.6f}% ({funding_per_bar.mean()*96*3*365.25*100:.1f}% ann.)")

    winners = []

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  COMBINED: X% Directional + Y% Funding Carry")
    print(f"{'='*90}")

    for gate in [0.05, 0.10, 0.15]:
        for bl in [0.30, 0.35, 0.40]:
            for bs in [0.20, 0.25]:
                for vt in [0.20, 0.25, 0.30]:
                    dir_pos = build_directional_positions(df, scalp, mtf, mb, rv, gate, bl, bs, vt)

                    # Directional returns
                    price_ret = df["close"].pct_change().fillna(0).values
                    dir_ret_series = np.roll(dir_pos, 1) * price_ret  # shift pos by 1
                    dir_ret_series[0] = 0

                    # Position change costs for directional
                    pos_changes = np.abs(np.diff(dir_pos, prepend=0))
                    dir_costs = pos_changes * (0.0004 + 0.0001)

                    dir_net = dir_ret_series - dir_costs

                    for dir_alloc in [0.3, 0.4, 0.5, 0.6, 0.7]:
                        fund_alloc = 1.0 - dir_alloc

                        # Combined return per bar
                        # Directional: dir_alloc * directional_return
                        # Funding: fund_alloc * funding_per_bar
                        # Funding carry has negligible costs (open once, hold forever)
                        combined_ret = dir_alloc * dir_net + fund_alloc * funding_per_bar

                        # Apply annual budget on COMBINED equity
                        years = df.index.year.values
                        ae, cy, blown = 1.0, years[0], False
                        final_ret = combined_ret.copy()

                        for i in range(1, len(final_ret)):
                            if years[i] != cy:
                                cy, ae, blown = years[i], 1.0, False
                            if blown:
                                # Only collect funding, no directional
                                final_ret[i] = fund_alloc * funding_per_bar[i]
                                ae *= (1 + final_ret[i])
                                if mb[i] > 0.5: blown = False
                            else:
                                ae *= (1 + final_ret[i])
                                if (1 - ae) >= 0.08:
                                    blown = True
                                    final_ret[i] = fund_alloc * funding_per_bar[i]

                        # Build equity
                        equity = pd.Series(
                            (1 + final_ret).cumprod() * 10000,
                            index=df.index
                        )

                        total = (equity.iloc[-1] / 10000 - 1) * 100
                        ret_series = pd.Series(final_ret, index=df.index)
                        ppy = int(365.25 * 24 * 3600 / df.index.to_series().diff().median().total_seconds())
                        sh = _sharpe(ret_series, ppy)
                        peak = equity.cummax()
                        dd = float(((equity - peak) / peak).min() * 100)

                        # Yearly
                        yearly = {}
                        for year, grp in ret_series.groupby(ret_series.index.year):
                            eq_yr = (1 + grp).cumprod()
                            yearly[int(year)] = round((eq_yr.iloc[-1] - 1) * 100, 2)

                        worst = min(yearly.values())
                        ap = worst > 0

                        if ap or worst > -3:
                            beats = "HODL" if total > h_ret else ""
                            tag = " ★ALL+★" if ap else ""
                            yp = "  ".join(f"{yr}:{ret:>+5.1f}%" for yr, ret in sorted(yearly.items()))
                            print(f"\n  D={dir_alloc:.0%} F={fund_alloc:.0%} g={gate} bL={bl} bS={bs} VT={vt}{tag}")
                            print(f"    {total:>+8.1f}%  Sh={sh:.2f}  DD={dd:.1f}% {beats}")
                            print(f"    {yp}")

                        if ap:
                            winners.append({
                                "dir": dir_alloc, "fund": fund_alloc,
                                "gate": gate, "bl": bl, "bs": bs, "vt": vt,
                                "total": total, "sharpe": sh, "dd": dd,
                                "worst": worst, "yearly": yearly,
                            })

    # ═══════════════════════════════════════════════════════════
    print(f"\n\n{'='*90}")
    if winners:
        print(f"  ★ ALL-YEARS-POSITIVE: {len(winners)} CONFIGURATIONS ★")
        print(f"{'='*90}")
        winners.sort(key=lambda x: x["sharpe"], reverse=True)
        for i, w in enumerate(winners[:20]):
            yp = "  ".join(f"{yr}:{ret:>+5.1f}%" for yr, ret in sorted(w["yearly"].items()))
            beats = "HODL" if w["total"] > h_ret else ""
            print(f"\n  #{i+1} Dir={w['dir']:.0%} Fund={w['fund']:.0%} "
                  f"gate={w['gate']} bL={w['bl']} bS={w['bs']} VT={w['vt']}")
            print(f"     {w['total']:>+8.1f}%  Sh={w['sharpe']:.2f}  DD={w['dd']:.1f}% {beats}")
            print(f"     {yp}")
    else:
        print(f"  No all-years-positive found.")

    print()


if __name__ == "__main__":
    main()
