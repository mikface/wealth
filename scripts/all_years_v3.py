#!/usr/bin/env python3
"""All-years-profitable search V3: zero in on the winning formula.

Key findings from V2:
- Annual Budget (15%) = +911%, Sharpe 1.14, but 2022 still -20%
- VT(20%)+AB(10%) = Sharpe 1.06, 2022=-12.3%
- BearCash+VT(30%)+AB(10%) = Sharpe 1.10, 2022=-13%

The blockers: 2022 (always -10% to -20%) and 2026 (sometimes -1%).

V3 approach:
1. Tighter annual budgets (1%-5%) with 0% residual
2. VT + tight AB combos
3. "Ramp-up" start of year (gradual position sizing increase)
4. Asymmetric budget: different budget for bull vs bear macro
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

    # Macro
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

    return df, long_pos, short_pos, macro_bull, rvol


def build_base(df, long_pos, short_pos, macro_bull, bull_base=0.50, bear_base=-0.25):
    signal_pos = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)
    is_flat = signal_pos == 0
    positions = signal_pos.copy()
    positions[is_flat] = np.where(macro_bull[is_flat] > 0.5, bull_base, bear_base)
    return positions


def apply_vol_targeting(positions, rvol, target_vol=0.30, max_leverage=1.5, min_scale=0.05):
    vol_scale = np.clip(target_vol / np.maximum(rvol, 0.01), min_scale, max_leverage)
    return positions * vol_scale


def apply_annual_budget(df, positions, max_loss=0.10, residual=0.05, recovery=None):
    """Annual loss budget with configurable residual exposure after trip.

    residual: fraction of normal exposure to maintain after budget blown (0=full cash)
    recovery: if set, resume normal trading if annual loss recovers to this level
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
            if recovery is not None and (1 - annual_equity) < recovery:
                budget_blown = False
        else:
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)
            if (1 - annual_equity) >= max_loss:
                budget_blown = True
                filtered[i] = positions[i] * residual

    return filtered


def apply_regime_annual_budget(df, positions, macro_bull,
                                bear_max_loss=0.05, bull_max_loss=0.20,
                                residual=0.0):
    """Different annual budget based on current macro regime.

    Bear: very tight budget (5%), cut losses fast
    Bull: loose budget (20%), allow normal volatility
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
            # Resume if we recover to positive for year
            if annual_equity >= 1.0:
                budget_blown = False
        else:
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)
            annual_loss = 1 - annual_equity
            is_bull = macro_bull[i] > 0.5
            limit = bull_max_loss if is_bull else bear_max_loss
            if annual_loss >= limit:
                budget_blown = True
                filtered[i] = positions[i] * residual

    return filtered


def apply_monthly_rampup(df, positions, ramp_months=2, start_scale=0.25):
    """Start each year at reduced exposure, ramp up over ramp_months.

    Month 1: start_scale
    Month 2: 0.5 * (1 + start_scale)
    Month 3+: full exposure

    Protects against January crashes (which happened in 2022).
    """
    months = df.index.month.values
    years = df.index.year.values
    filtered = positions.copy()

    current_year = years[0]
    start_month = months[0]

    for i in range(len(filtered)):
        if years[i] != current_year:
            current_year = years[i]
            start_month = months[i]

        months_in = months[i] - start_month
        if months_in < 0:
            months_in += 12

        if months_in < ramp_months:
            scale = start_scale + (1.0 - start_scale) * (months_in / ramp_months)
            filtered[i] = positions[i] * scale

    return filtered


def apply_rolling_monthly_budget(df, positions, lookback_bars=8640, max_loss=0.08, residual=0.0):
    """Rolling 30-day loss budget instead of calendar year.

    If the strategy has lost more than max_loss in the last lookback_bars (30 days),
    reduce exposure. This is more responsive than annual budget.

    8640 bars = 30 days * 288 bars/day
    """
    price_ret = df["close"].pct_change().fillna(0).values
    n = len(positions)
    filtered = positions.copy()

    # Track bar-by-bar returns for rolling window
    strat_returns = np.zeros(n)
    equity = np.ones(n)

    for i in range(1, n):
        ret = filtered[i-1] * price_ret[i]
        strat_returns[i] = ret
        equity[i] = equity[i-1] * (1 + ret)

        # Rolling lookback return
        start = max(0, i - lookback_bars)
        if equity[start] > 0:
            rolling_ret = equity[i] / equity[start] - 1
        else:
            rolling_ret = 0

        if rolling_ret < -max_loss:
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

    parts = []
    worst_year = 999
    for _, row in yb.iterrows():
        yr = int(row["year"])
        s = row["return_pct"]
        parts.append(f"{yr}:{s:>+6.1f}%")
        if s < worst_year:
            worst_year = s

    print(f"\n  {label}{tag}")
    print(f"    {r.total_return_pct:>+8.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}%{beats}")
    print(f"    {'  '.join(parts)}")
    return r, all_positive, worst_year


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
    near_misses = []

    def track(label, r, ap, worst):
        if ap:
            winners.append((label, r, worst))
        elif worst > -5.0:  # near miss: worst year > -5%
            near_misses.append((label, r, worst))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  ULTRA-TIGHT ANNUAL BUDGETS (residual=0%)")
    print(f"{'='*90}")

    for max_loss in [0.01, 0.02, 0.03, 0.05, 0.08]:
        for base_name, base_pos in [("Control", base), ("BearCash", base_cash)]:
            pos = apply_annual_budget(df, base_pos, max_loss=max_loss, residual=0.0)
            label = f"{base_name}+AB({max_loss:.0%},res=0%)"
            r, ap, w = run_test(label, df, pos, h_yb, h_ret)
            track(label, r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  VT + ULTRA-TIGHT AB (residual=0%)")
    print(f"{'='*90}")

    for tv in [0.15, 0.20, 0.25, 0.30]:
        for max_loss in [0.02, 0.03, 0.05, 0.08, 0.10]:
            for base_name, base_pos in [("Ctrl", base), ("BCash", base_cash)]:
                vpos = apply_vol_targeting(base_pos, rvol, target_vol=tv, max_leverage=1.5)
                pos = apply_annual_budget(df, vpos, max_loss=max_loss, residual=0.0)
                label = f"{base_name}+VT({tv:.0%})+AB({max_loss:.0%},0)"
                r, ap, w = run_test(label, df, pos, h_yb, h_ret)
                track(label, r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  REGIME-DEPENDENT ANNUAL BUDGET")
    print(f"{'='*90}")

    for bear_lim in [0.03, 0.05, 0.08]:
        for bull_lim in [0.15, 0.20, 0.30]:
            for base_name, base_pos in [("Ctrl", base), ("BCash", base_cash)]:
                pos = apply_regime_annual_budget(df, base_pos, macro_bull,
                                                  bear_max_loss=bear_lim,
                                                  bull_max_loss=bull_lim, residual=0.0)
                label = f"{base_name}+RAB(bear={bear_lim:.0%},bull={bull_lim:.0%})"
                r, ap, w = run_test(label, df, pos, h_yb, h_ret)
                track(label, r, ap, w)

    # VT + Regime Budget
    for tv in [0.20, 0.30]:
        for bear_lim in [0.03, 0.05]:
            for bull_lim in [0.15, 0.20]:
                for base_name, base_pos in [("Ctrl", base), ("BCash", base_cash)]:
                    vpos = apply_vol_targeting(base_pos, rvol, target_vol=tv, max_leverage=1.5)
                    pos = apply_regime_annual_budget(df, vpos, macro_bull,
                                                      bear_max_loss=bear_lim,
                                                      bull_max_loss=bull_lim, residual=0.0)
                    label = f"{base_name}+VT({tv:.0%})+RAB({bear_lim:.0%},{bull_lim:.0%})"
                    r, ap, w = run_test(label, df, pos, h_yb, h_ret)
                    track(label, r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  MONTHLY RAMP-UP + BUDGET")
    print(f"{'='*90}")

    for ramp in [1, 2, 3]:
        for start_scale in [0.10, 0.25]:
            for max_loss in [0.05, 0.08]:
                rpos = apply_monthly_rampup(df, base, ramp_months=ramp, start_scale=start_scale)
                pos = apply_annual_budget(df, rpos, max_loss=max_loss, residual=0.0)
                label = f"Ramp({ramp}m,{start_scale:.0%})+AB({max_loss:.0%})"
                r, ap, w = run_test(label, df, pos, h_yb, h_ret)
                track(label, r, ap, w)

    # VT + ramp + budget
    for tv in [0.20, 0.30]:
        rpos = apply_vol_targeting(base, rvol, target_vol=tv, max_leverage=1.5)
        rpos = apply_monthly_rampup(df, rpos, ramp_months=2, start_scale=0.25)
        for max_loss in [0.03, 0.05, 0.08]:
            pos = apply_annual_budget(df, rpos, max_loss=max_loss, residual=0.0)
            label = f"VT({tv:.0%})+Ramp(2m)+AB({max_loss:.0%})"
            r, ap, w = run_test(label, df, pos, h_yb, h_ret)
            track(label, r, ap, w)

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  ROLLING MONTHLY BUDGET")
    print(f"{'='*90}")

    for lookback_days in [14, 30, 60]:
        for max_loss in [0.05, 0.08, 0.10]:
            lookback_bars = lookback_days * 288
            pos = apply_rolling_monthly_budget(df, base, lookback_bars=lookback_bars,
                                               max_loss=max_loss, residual=0.0)
            label = f"Rolling({lookback_days}d,{max_loss:.0%})"
            r, ap, w = run_test(label, df, pos, h_yb, h_ret)
            track(label, r, ap, w)

    # VT + rolling
    for tv in [0.20, 0.30]:
        vpos = apply_vol_targeting(base, rvol, target_vol=tv, max_leverage=1.5)
        for lookback_days in [30, 60]:
            for max_loss in [0.05, 0.08]:
                lookback_bars = lookback_days * 288
                pos = apply_rolling_monthly_budget(df, vpos, lookback_bars=lookback_bars,
                                                   max_loss=max_loss, residual=0.0)
                label = f"VT({tv:.0%})+Roll({lookback_days}d,{max_loss:.0%})"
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
        print(f"  No all-years-positive found. Near misses (worst year > -5%):")
        print(f"{'='*90}")
        near_misses.sort(key=lambda x: x[2], reverse=True)  # sort by worst year
        for label, r, w in near_misses[:15]:
            yb = yearly_breakdown(r)
            parts = [f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb.iterrows()]
            beats = "HODL" if r.total_return_pct > h_ret else ""
            print(f"\n  {label}  (worst={w:+.1f}%)")
            print(f"    {r.total_return_pct:>+8.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}% {beats}")
            print(f"    {'  '.join(parts)}")

    print()


if __name__ == "__main__":
    main()
