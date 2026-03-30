#!/usr/bin/env python3
"""All-years-profitable V5: precision grid search around best configs.

Best near misses from V4:
- BCash+VT(15%)+ABr(5%,res=5%): 2022=-6.5%, 2026=-0.1%, Sh=1.11
- BCash+VT(15%)+AB(5%,0): 2022=-5.6%, 2026=-0.1%, Sh=1.13
- BCash+VT(15%)+ABr(2%,res=5%): worst=-3.7%, Sh=0.85

Strategy: fine-tune VT, AB, residual, bear baseline around these configs.
Also try: small positive bear baseline (earn passive yield in bear).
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


def get_base_data(df_5m, df_4h):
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

    df_4h_c = df_4h.copy()
    df_4h_c["macro_ema"] = ema(df_4h_c["close"], 200)
    df_4h_c["macro_bull"] = (df_4h_c["close"] > df_4h_c["macro_ema"]).astype(float)
    df_4h_c["rvol"] = df_4h_c["close"].pct_change().rolling(50).std() * np.sqrt(6 * 365.25)

    cols = df_4h_c[["macro_bull", "rvol"]].copy()
    cols.index = cols.index + pd.Timedelta(hours=4)
    if df.index.dtype != cols.index.dtype:
        cols.index = cols.index.as_unit(df.index.unit)

    aligned = pd.merge_asof(df[["close"]], cols, left_index=True, right_index=True, direction="backward")
    return df, long_pos, short_pos, aligned["macro_bull"].fillna(0).values, aligned["rvol"].fillna(0.5).values


def build_base(df, long_pos, short_pos, macro_bull, bull_base=0.50, bear_base=0.0):
    signal_pos = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)
    is_flat = signal_pos == 0
    positions = signal_pos.copy()
    positions[is_flat] = np.where(macro_bull[is_flat] > 0.5, bull_base, bear_base)
    return positions


def apply_vol_targeting(positions, rvol, target_vol=0.15, max_leverage=1.5):
    vol_scale = np.clip(target_vol / np.maximum(rvol, 0.01), 0.05, max_leverage)
    return positions * vol_scale


def apply_budget_with_recovery(df, positions, max_loss=0.05, residual=0.05):
    """Annual budget: trip at max_loss, reduce to residual, resume when annual P&L recovers to 0."""
    price_ret = df["close"].pct_change().fillna(0).values
    n = len(positions)
    filtered = positions.copy()
    years = df.index.year.values
    annual_equity = 1.0
    current_year = years[0]
    blown = False

    for i in range(1, n):
        if years[i] != current_year:
            current_year = years[i]
            annual_equity = 1.0
            blown = False
        if blown:
            filtered[i] = positions[i] * residual
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)
            if annual_equity >= 1.0:
                blown = False
        else:
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)
            if (1 - annual_equity) >= max_loss:
                blown = True
                filtered[i] = positions[i] * residual
    return filtered


def apply_ab_zero(df, positions, max_loss=0.05):
    """Annual budget with 0% residual (full cash after trip)."""
    price_ret = df["close"].pct_change().fillna(0).values
    n = len(positions)
    filtered = positions.copy()
    years = df.index.year.values
    annual_equity = 1.0
    current_year = years[0]
    blown = False

    for i in range(1, n):
        if years[i] != current_year:
            current_year = years[i]
            annual_equity = 1.0
            blown = False
        if blown:
            filtered[i] = 0.0
            equity_frozen = annual_equity  # no change
        else:
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)
            if (1 - annual_equity) >= max_loss:
                blown = True
                filtered[i] = 0.0
    return filtered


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
    print(f"  HODL: {h_ret:+,.1f}%")

    df, long_pos, short_pos, macro_bull, rvol = get_base_data(df_5m, df_4h)

    winners = []
    results = []

    # ═══════════════════════════════════════════════════════════
    # Grid search around best configs
    # ═══════════════════════════════════════════════════════════

    target_vols = [0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18]
    bull_bases = [0.40, 0.45, 0.50, 0.55, 0.60]
    bear_bases = [-0.10, -0.05, 0.0, 0.05, 0.10]
    ab_levels = [0.03, 0.04, 0.05, 0.06, 0.07]
    residuals = [0.0, 0.03, 0.05, 0.08, 0.10]

    total = len(target_vols) * len(bull_bases) * len(bear_bases) * len(ab_levels) * len(residuals)
    print(f"\n  Grid search: {total:,} configurations")
    print(f"  VT: {[f'{v:.0%}' for v in target_vols]}")
    print(f"  Bull base: {bull_bases}")
    print(f"  Bear base: {bear_bases}")
    print(f"  AB levels: {[f'{a:.0%}' for a in ab_levels]}")
    print(f"  Residuals: {[f'{r:.0%}' for r in residuals]}")

    count = 0
    for tv in target_vols:
        for bb in bull_bases:
            for brb in bear_bases:
                for ab in ab_levels:
                    for res in residuals:
                        base = build_base(df, long_pos, short_pos, macro_bull, bb, brb)
                        vpos = apply_vol_targeting(base, rvol, target_vol=tv)

                        if res == 0.0:
                            pos = apply_ab_zero(df, vpos, max_loss=ab)
                        else:
                            pos = apply_budget_with_recovery(df, vpos, max_loss=ab, residual=res)

                        r = run_backtest(df, pos, leverage=1)
                        yb = yearly_breakdown(r)

                        yearly_rets = {int(row["year"]): row["return_pct"] for _, row in yb.iterrows()}
                        worst = min(yearly_rets.values())
                        all_pos = worst > 0

                        if all_pos or worst > -2.0:
                            results.append({
                                "tv": tv, "bb": bb, "brb": brb, "ab": ab, "res": res,
                                "total": r.total_return_pct, "sharpe": r.sharpe,
                                "dd": r.max_drawdown_pct, "worst": worst,
                                "all_pos": all_pos, "yearly": yearly_rets,
                                "result": r,
                            })

                        if all_pos:
                            winners.append({
                                "tv": tv, "bb": bb, "brb": brb, "ab": ab, "res": res,
                                "total": r.total_return_pct, "sharpe": r.sharpe,
                                "dd": r.max_drawdown_pct, "worst": worst,
                                "yearly": yearly_rets, "result": r,
                            })

                        count += 1
                        if count % 1000 == 0:
                            print(f"  ... {count:,}/{total:,} ({len(winners)} winners, {len(results)} near)")

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    if winners:
        print(f"  ★ ALL-YEARS-POSITIVE: {len(winners)} CONFIGURATIONS FOUND ★")
        print(f"{'='*90}")

        # Sort by Sharpe
        winners.sort(key=lambda x: x["sharpe"], reverse=True)

        for i, w in enumerate(winners[:30]):
            yparts = [f"{yr}:{ret:>+5.1f}%" for yr, ret in sorted(w["yearly"].items())]
            beats = "HODL" if w["total"] > h_ret else ""
            print(f"\n  #{i+1} VT={w['tv']:.0%} BB={w['bb']:.2f} BrB={w['brb']:+.2f}"
                  f" AB={w['ab']:.0%} Res={w['res']:.0%}")
            print(f"     {w['total']:>+8.1f}%  Sh={w['sharpe']:.2f}  DD={w['dd']:.1f}%"
                  f"  worst={w['worst']:+.1f}% {beats}")
            print(f"     {'  '.join(yparts)}")

        # Summary stats
        print(f"\n  Winner stats:")
        sharpes = [w["sharpe"] for w in winners]
        totals = [w["total"] for w in winners]
        print(f"    Sharpe range: {min(sharpes):.2f} - {max(sharpes):.2f}")
        print(f"    Return range: {min(totals):+.1f}% - {max(totals):+.1f}%")
        print(f"    Beating HODL: {sum(1 for w in winners if w['total'] > h_ret)}/{len(winners)}")
    else:
        print(f"  No all-years-positive found. Top near misses (worst > -2%):")
        print(f"{'='*90}")

        results.sort(key=lambda x: x["worst"], reverse=True)
        for i, w in enumerate(results[:20]):
            yparts = [f"{yr}:{ret:>+5.1f}%" for yr, ret in sorted(w["yearly"].items())]
            beats = "HODL" if w["total"] > h_ret else ""
            print(f"\n  #{i+1} VT={w['tv']:.0%} BB={w['bb']:.2f} BrB={w['brb']:+.2f}"
                  f" AB={w['ab']:.0%} Res={w['res']:.0%}")
            print(f"     {w['total']:>+8.1f}%  Sh={w['sharpe']:.2f}  DD={w['dd']:.1f}%"
                  f"  worst={w['worst']:+.1f}% {beats}")
            print(f"     {'  '.join(yparts)}")

    print()


if __name__ == "__main__":
    main()
