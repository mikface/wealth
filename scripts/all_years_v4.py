#!/usr/bin/env python3
"""All-years-profitable V4: fix the budget-trips-in-bull-years problem.

Near misses from V3:
- BCash+VT(20%)+AB(2%,0): worst -2.8%, total +59%, Sh=0.72, DD=-21.7%
  Problem: budget trips in 2024/2025 (good years with early drawdowns)

Fixes to test:
1. Bear-only budget: only apply annual budget when macro is bear
2. Small residual: use 5-10% residual instead of 0% after trip
3. Budget with recovery: resume if year-P&L recovers above 0
4. Momentum gate: only apply budget when momentum is negative
5. Mixed: VT in bull, tight budget in bear, no budget in bull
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


def build_base(df, long_pos, short_pos, macro_bull, bull_base=0.50, bear_base=-0.25):
    signal_pos = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)
    is_flat = signal_pos == 0
    positions = signal_pos.copy()
    positions[is_flat] = np.where(macro_bull[is_flat] > 0.5, bull_base, bear_base)
    return positions


def apply_vol_targeting(positions, rvol, target_vol=0.20, max_leverage=1.5):
    vol_scale = np.clip(target_vol / np.maximum(rvol, 0.01), 0.05, max_leverage)
    return positions * vol_scale


def apply_bear_only_budget(df, positions, macro_bull, bear_max_loss=0.02, residual=0.0):
    """Annual budget only active during bear macro. Bull macro trades freely.

    Key insight: 2024/2025 trip the budget during brief drawdowns in bull markets.
    Solution: only count losses toward budget when in bear regime.
    In bull regime, trade normally regardless of annual P&L.
    """
    price_ret = df["close"].pct_change().fillna(0).values
    n = len(positions)
    filtered = positions.copy()
    years = df.index.year.values

    annual_equity = 1.0
    current_year = years[0]
    bear_budget_blown = False

    for i in range(1, n):
        if years[i] != current_year:
            current_year = years[i]
            annual_equity = 1.0
            bear_budget_blown = False

        is_bull = macro_bull[i] > 0.5

        if bear_budget_blown and not is_bull:
            # Stay at residual while in bear after budget blown
            filtered[i] = positions[i] * residual
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)
        elif bear_budget_blown and is_bull:
            # Resume normal trading when macro flips to bull
            bear_budget_blown = False
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)
        else:
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)

            # Only trip budget in bear regime
            if not is_bull and (1 - annual_equity) >= bear_max_loss:
                bear_budget_blown = True
                filtered[i] = positions[i] * residual

    return filtered


def apply_budget_with_recovery(df, positions, max_loss=0.02, residual=0.10,
                                recovery_threshold=0.0):
    """Annual budget that resumes when annual P&L recovers.

    After trip: switch to residual exposure (small but nonzero)
    Resume when: annual_equity >= 1.0 + recovery_threshold

    The small residual allows equity to recover in good markets.
    """
    price_ret = df["close"].pct_change().fillna(0).values
    n = len(positions)
    filtered = positions.copy()
    years = df.index.year.values

    annual_equity = 1.0
    current_year = years[0]
    budget_blown = False

    for i in range(1, n):
        if years[i] != current_year:
            current_year = years[i]
            annual_equity = 1.0
            budget_blown = False

        if budget_blown:
            filtered[i] = positions[i] * residual
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)
            # Check recovery
            if annual_equity >= 1.0 + recovery_threshold:
                budget_blown = False
        else:
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)
            if (1 - annual_equity) >= max_loss:
                budget_blown = True
                filtered[i] = positions[i] * residual

    return filtered


def apply_mixed_regime_sizing(df, positions, macro_bull, rvol,
                               bull_target_vol=0.30, bear_target_vol=0.10,
                               bear_max_loss=0.03, bear_residual=0.0):
    """Different sizing regime for bull vs bear.

    Bull: vol-targeted at higher level, no budget
    Bear: vol-targeted at lower level + tight annual budget
    """
    price_ret = df["close"].pct_change().fillna(0).values
    n = len(positions)
    filtered = positions.copy()
    years = df.index.year.values

    # Apply vol targeting regime-dependently
    for i in range(n):
        is_bull = macro_bull[i] > 0.5
        tv = bull_target_vol if is_bull else bear_target_vol
        vol_scale = np.clip(tv / max(rvol[i], 0.01), 0.05, 1.5)
        filtered[i] = positions[i] * vol_scale

    # Apply bear-only budget on top
    annual_equity = 1.0
    current_year = years[0]
    bear_budget_blown = False

    for i in range(1, n):
        if years[i] != current_year:
            current_year = years[i]
            annual_equity = 1.0
            bear_budget_blown = False

        is_bull = macro_bull[i] > 0.5

        if bear_budget_blown and not is_bull:
            filtered[i] = filtered[i] * bear_residual
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)
        elif bear_budget_blown and is_bull:
            bear_budget_blown = False
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)
        else:
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)

            if not is_bull and (1 - annual_equity) >= bear_max_loss:
                bear_budget_blown = True

    return filtered


def apply_ab_with_min_residual(df, positions, max_loss=0.02, residual=0.0):
    """Standard annual budget with 0 residual (from V3)."""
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
        else:
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)
            if (1 - annual_equity) >= max_loss:
                blown = True
                filtered[i] = positions[i] * residual
    return filtered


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
    tag = " ★ALL+★" if all_positive else ""
    beats = " HODL" if r.total_return_pct > h_ret else ""
    worst = min(row["return_pct"] for _, row in yb.iterrows())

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

    df, long_pos, short_pos, macro_bull, rvol = get_base_data(df_5m, df_4h)

    base = build_base(df, long_pos, short_pos, macro_bull, 0.50, -0.25)
    base_cash = build_base(df, long_pos, short_pos, macro_bull, 0.50, 0.0)

    winners = []
    near = []

    def track(label, r, ap, w):
        if ap: winners.append((label, r, w))
        elif w > -5: near.append((label, r, w))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  BEAR-ONLY BUDGET (resumes when macro flips bull)")
    print(f"{'='*90}")

    for base_name, bp in [("Ctrl", base), ("BCash", base_cash)]:
        for tv in [0.15, 0.20, 0.25, 0.30]:
            vpos = apply_vol_targeting(bp, rvol, target_vol=tv)
            for bear_lim in [0.01, 0.02, 0.03, 0.05]:
                pos = apply_bear_only_budget(df, vpos, macro_bull, bear_max_loss=bear_lim, residual=0.0)
                label = f"{base_name}+VT({tv:.0%})+BearAB({bear_lim:.0%})"
                r, ap, w = run_test(label, df, pos, h_yb, h_ret)
                track(label, r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  BUDGET WITH RECOVERY (small residual, resume on recovery)")
    print(f"{'='*90}")

    for base_name, bp in [("Ctrl", base), ("BCash", base_cash)]:
        for tv in [0.15, 0.20, 0.25]:
            vpos = apply_vol_targeting(bp, rvol, target_vol=tv)
            for max_loss in [0.02, 0.03, 0.05]:
                for residual in [0.05, 0.10, 0.20]:
                    pos = apply_budget_with_recovery(df, vpos, max_loss=max_loss,
                                                      residual=residual, recovery_threshold=0.0)
                    label = f"{base_name}+VT({tv:.0%})+ABr({max_loss:.0%},res={residual:.0%})"
                    r, ap, w = run_test(label, df, pos, h_yb, h_ret)
                    track(label, r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  MIXED REGIME SIZING (bull=aggressive VT, bear=conservative VT+budget)")
    print(f"{'='*90}")

    for base_name, bp in [("Ctrl", base), ("BCash", base_cash)]:
        for bull_tv in [0.25, 0.30, 0.40]:
            for bear_tv in [0.05, 0.10, 0.15]:
                for bear_lim in [0.02, 0.03, 0.05]:
                    pos = apply_mixed_regime_sizing(
                        df, bp, macro_bull, rvol,
                        bull_target_vol=bull_tv, bear_target_vol=bear_tv,
                        bear_max_loss=bear_lim, bear_residual=0.0,
                    )
                    label = f"{base_name}+Mix(b={bull_tv:.0%},br={bear_tv:.0%},lim={bear_lim:.0%})"
                    r, ap, w = run_test(label, df, pos, h_yb, h_ret)
                    track(label, r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n\n{'='*90}")
    if winners:
        print(f"  ★ ALL-YEARS-POSITIVE WINNERS ★ ({len(winners)} found)")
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
        for label, r, w in near[:15]:
            yb = yearly_breakdown(r)
            parts = [f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb.iterrows()]
            beats = "HODL" if r.total_return_pct > h_ret else ""
            print(f"\n  {label}  (worst={w:+.1f}%)")
            print(f"    {r.total_return_pct:>+8.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}% {beats}")
            print(f"    {'  '.join(parts)}")

    print()


if __name__ == "__main__":
    main()
