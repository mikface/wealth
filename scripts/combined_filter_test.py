#!/usr/bin/env python3
"""Combine macro trend filter + equity curve sizing for all-weather performance."""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.indicators.technical import ema
from src.backtest.engine import (
    BacktestResult, _extract_trades, _sharpe, _max_drawdown,
    _periods_per_year, yearly_breakdown, run_dual_backtest,
)


def build_macro_gated_positions(df_5m, df_4h, long_params, short_params, macro_period):
    """Build dual-stream positions with macro EMA gating entries."""
    df_4h = df_4h.copy()
    df_4h["macro_ema"] = ema(df_4h["close"], macro_period)

    macro_df = pd.DataFrame({
        "macro_bull": (df_4h["close"] > df_4h["macro_ema"]).astype(int),
        "macro_bear": (df_4h["close"] < df_4h["macro_ema"]).astype(int),
    }, index=df_4h.index)
    macro_df.index = macro_df.index + pd.Timedelta(hours=4)
    if df_5m.index.dtype != macro_df.index.dtype:
        macro_df.index = macro_df.index.as_unit(df_5m.index.unit)

    aligned = pd.merge_asof(
        df_5m[["close"]], macro_df,
        left_index=True, right_index=True, direction="backward",
    )
    macro_bull = aligned["macro_bull"].fillna(0).values.astype(bool)
    macro_bear = aligned["macro_bear"].fillna(0).values.astype(bool)

    # Build ScalpV2 signals
    long_strat = ScalpV2(params=long_params)
    df_long = long_strat.prepare_data(df_5m, df_4h)
    el, xl, _, _ = long_strat.generate_signals(df_long)

    short_strat = ScalpV2(params=short_params)
    df_short = short_strat.prepare_data(df_5m, df_4h)
    _, _, es, xs = short_strat.generate_signals(df_short)

    valid = df_long["adx_4h"].notna() & df_long["rsi"].notna() & df_short["rsi"].notna()
    df = df_long[valid].copy()
    el, xl = el[valid], xl[valid]
    es, xs = es[valid], xs[valid]
    mb = macro_bull[valid]
    mbear = macro_bear[valid]

    # Gate entries
    el_gated = el & pd.Series(mb, index=el.index)
    es_gated = es & pd.Series(mbear, index=es.index)

    long_pos = build_positions(
        el_gated.values, xl.values,
        np.zeros(len(el), dtype=bool), np.zeros(len(el), dtype=bool),
    )
    short_pos = build_positions(
        np.zeros(len(es), dtype=bool), np.zeros(len(es), dtype=bool),
        es_gated.values, xs.values,
    )
    return df, long_pos, short_pos


def run_with_equity_curve(
    df, long_pos, short_pos,
    leverage=1, fee_rate=0.0004, slippage=0.0001,
    initial_capital=10_000,
    eq_lookback=1000, eq_scale=0.5,
):
    """Dual-stream backtest with equity curve position sizing."""
    price_ret = df["close"].pct_change().fillna(0).values
    cost_per_change = (fee_rate + slippage) * leverage

    lpos = long_pos.astype(np.float64)
    spos = short_pos.astype(np.float64)
    n = len(df)

    equity = np.zeros(n)
    equity[0] = initial_capital
    net_ret = np.zeros(n)

    for i in range(1, n):
        # Equity curve scaling
        scale = 1.0
        if i >= eq_lookback:
            eq_sma = np.mean(equity[i - eq_lookback:i])
            if equity[i - 1] < eq_sma:
                scale = eq_scale

        l_ret = lpos[i - 1] * price_ret[i] * leverage
        l_cost = abs(lpos[i] - lpos[i - 1]) * cost_per_change
        s_ret = spos[i - 1] * price_ret[i] * leverage
        s_cost = abs(spos[i] - spos[i - 1]) * cost_per_change

        bar_ret = scale * (0.5 * (l_ret - l_cost) + 0.5 * (s_ret - s_cost))
        net_ret[i] = bar_ret
        equity[i] = equity[i - 1] * (1 + bar_ret)

    equity_s = pd.Series(equity, index=df.index)
    net_ret_s = pd.Series(net_ret, index=df.index)

    combined_pos = pd.Series(lpos, index=df.index)
    combined_pos[spos != 0] = spos[spos != 0]
    trades = _extract_trades(df, combined_pos, leverage, fee_rate, slippage)

    total_return_pct = (equity[-1] / initial_capital - 1) * 100
    sharpe = _sharpe(net_ret_s, periods_per_year=_periods_per_year(df))
    max_dd = _max_drawdown(equity_s)

    if len(trades) > 0:
        win_rate = (trades["net_return_pct"] > 0).mean() * 100
        gp = trades.loc[trades["net_return_pct"] > 0, "net_return_pct"].sum()
        gl = trades.loc[trades["net_return_pct"] < 0, "net_return_pct"].abs().sum()
        pf = gp / gl if gl > 0 else float("inf")
    else:
        win_rate, pf = 0.0, 0.0

    return BacktestResult(
        equity=equity_s, returns=net_ret_s, trades=trades,
        total_return_pct=total_return_pct, sharpe=sharpe,
        max_drawdown_pct=max_dd, win_rate=win_rate,
        profit_factor=pf, num_trades=len(trades), leverage=leverage,
    )


def fmt_yearly(r):
    yb = yearly_breakdown(r)
    return "  ".join(f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb.iterrows())


def main():
    print("Loading data...")
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")

    long_params = ScalpV2Params(
        ema_pullback=63, rsi_period=28, rsi_threshold=30,
        ema_fast=63, ema_slow=300, confluence_threshold=6,
    )
    short_params = ScalpV2Params(
        ema_pullback=100, rsi_period=32, rsi_threshold=25,
        ema_fast=20, ema_slow=100, confluence_threshold=8,
    )

    # ── Build position arrays ─────────────────────────────────
    from scripts.run_combined import build_long_short_positions

    # Baseline (no filters)
    df_base, lp_base, sp_base = build_long_short_positions(df_5m, df_4h, long_params, short_params)
    r_base = run_dual_backtest(df_base, lp_base, sp_base, leverage=1)

    print(f"\n{'='*80}")
    print(f"  Combined Filter Test: Macro EMA + Equity Curve — ScalpV2 5m Dual-Stream")
    print(f"{'='*80}")

    print(f"\n  1. Baseline (no filters):")
    print(f"     Total: {r_base.total_return_pct:>+8.1f}%  Sharpe: {r_base.sharpe:.2f}  MaxDD: {r_base.max_drawdown_pct:.1f}%  Trades: {r_base.num_trades}")
    print(f"     {fmt_yearly(r_base)}")

    # 2. Equity curve only
    print(f"\n  2. Equity curve half (SMA 1000) only:")
    r_eq = run_with_equity_curve(df_base, lp_base, sp_base, eq_lookback=1000, eq_scale=0.5)
    print(f"     Total: {r_eq.total_return_pct:>+8.1f}%  Sharpe: {r_eq.sharpe:.2f}  MaxDD: {r_eq.max_drawdown_pct:.1f}%")
    print(f"     {fmt_yearly(r_eq)}")

    # 3. Macro EMA(200) only
    print(f"\n  3. Macro EMA(200) filter only:")
    df_m, lp_m, sp_m = build_macro_gated_positions(df_5m, df_4h, long_params, short_params, 200)
    r_macro = run_dual_backtest(df_m, lp_m, sp_m, leverage=1)
    print(f"     Total: {r_macro.total_return_pct:>+8.1f}%  Sharpe: {r_macro.sharpe:.2f}  MaxDD: {r_macro.max_drawdown_pct:.1f}%  Trades: {r_macro.num_trades}")
    print(f"     {fmt_yearly(r_macro)}")

    # 4. Combined: macro + equity curve
    print(f"\n  4. Macro EMA(200) + Equity curve half (SMA 1000):")
    r_combo = run_with_equity_curve(df_m, lp_m, sp_m, eq_lookback=1000, eq_scale=0.5)
    print(f"     Total: {r_combo.total_return_pct:>+8.1f}%  Sharpe: {r_combo.sharpe:.2f}  MaxDD: {r_combo.max_drawdown_pct:.1f}%")
    print(f"     {fmt_yearly(r_combo)}")

    # 5. Grid search: different combos
    print(f"\n{'='*80}")
    print(f"  Grid search: macro EMA period × equity curve lookback")
    print(f"{'='*80}")

    best = None
    best_sharpe = -999

    for macro_p in [0, 100, 150, 200]:
        for eq_lb in [0, 500, 1000, 2000]:
            if macro_p == 0 and eq_lb == 0:
                r = r_base
                df_used, lp_used, sp_used = df_base, lp_base, sp_base
            elif macro_p == 0:
                r = run_with_equity_curve(df_base, lp_base, sp_base, eq_lookback=eq_lb)
                df_used, lp_used, sp_used = df_base, lp_base, sp_base
            elif eq_lb == 0:
                df_used, lp_used, sp_used = build_macro_gated_positions(
                    df_5m, df_4h, long_params, short_params, macro_p)
                r = run_dual_backtest(df_used, lp_used, sp_used)
            else:
                df_used, lp_used, sp_used = build_macro_gated_positions(
                    df_5m, df_4h, long_params, short_params, macro_p)
                r = run_with_equity_curve(df_used, lp_used, sp_used, eq_lookback=eq_lb)

            yb = yearly_breakdown(r)
            min_yr = yb["return_pct"].min() if len(yb) > 0 else -999
            label = f"M{macro_p:>3} EQ{eq_lb:>5}"

            if r.sharpe > best_sharpe:
                best_sharpe = r.sharpe
                best = (macro_p, eq_lb, r)

            years_str = "  ".join(f"{int(row['year'])}:{row['return_pct']:>+5.0f}%" for _, row in yb.iterrows())
            print(f"  {label}: Tot={r.total_return_pct:>+7.1f}% Sh={r.sharpe:>5.2f} DD={r.max_drawdown_pct:>6.1f}% "
                  f"MinYr={min_yr:>+6.1f}%  {years_str}")

    # Show best
    bp, beq, br = best
    print(f"\n  Best by Sharpe: Macro={bp} EqLB={beq}")
    print(f"    Total: {br.total_return_pct:>+8.1f}%  Sharpe: {br.sharpe:.2f}  MaxDD: {br.max_drawdown_pct:.1f}%")
    print(f"    {fmt_yearly(br)}")

    # Show leverage scaling for best config
    print(f"\n  Leverage scaling for best config:")
    if bp > 0:
        df_best, lp_best, sp_best = build_macro_gated_positions(
            df_5m, df_4h, long_params, short_params, bp)
    else:
        df_best, lp_best, sp_best = df_base, lp_base, sp_base

    for lev in [1, 2, 3, 5]:
        if beq > 0:
            r = run_with_equity_curve(df_best, lp_best, sp_best, leverage=lev, eq_lookback=beq)
        else:
            r = run_dual_backtest(df_best, lp_best, sp_best, leverage=lev)
        print(f"    {lev}x: Total={r.total_return_pct:>+10,.1f}%  MaxDD={r.max_drawdown_pct:.1f}%"
              f"  Sharpe={r.sharpe:.2f}  {fmt_yearly(r)}")


if __name__ == "__main__":
    main()
