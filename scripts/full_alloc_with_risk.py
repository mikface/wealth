#!/usr/bin/env python3
"""Full allocation + equity curve risk management vs HODL."""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.backtest.engine import (
    BacktestResult, _extract_trades, _sharpe, _max_drawdown,
    _periods_per_year, yearly_breakdown,
)


def run_with_equity_curve(
    df, positions, leverage=1, fee_rate=0.0004, slippage=0.0001,
    initial_capital=10_000, eq_lookback=0, eq_scale=0.5,
):
    """Single-stream backtest with equity curve sizing."""
    price_ret = df["close"].pct_change().fillna(0).values
    cost_per_change = (fee_rate + slippage) * leverage

    pos = positions.astype(np.float64)
    n = len(df)

    equity = np.zeros(n)
    equity[0] = initial_capital
    net_ret = np.zeros(n)

    for i in range(1, n):
        scale = 1.0
        if eq_lookback > 0 and i >= eq_lookback:
            eq_sma = np.mean(equity[i - eq_lookback:i])
            if equity[i - 1] < eq_sma:
                scale = eq_scale

        bar_ret = scale * (
            pos[i - 1] * price_ret[i] * leverage
            - abs(pos[i] - pos[i - 1]) * cost_per_change
        )
        net_ret[i] = bar_ret
        equity[i] = equity[i - 1] * (1 + bar_ret)

    equity_s = pd.Series(equity, index=df.index)
    net_ret_s = pd.Series(net_ret, index=df.index)
    pos_s = pd.Series(pos, index=df.index)
    trades = _extract_trades(df, pos_s, leverage, fee_rate, slippage)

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


def hodl_yearly(df):
    rows = []
    for year in sorted(df.index.year.unique()):
        yr = df[df.index.year == year]
        ret = (yr["close"].iloc[-1] / yr["close"].iloc[0] - 1) * 100
        peak = yr["close"].cummax()
        dd = ((yr["close"] - peak) / peak).min() * 100
        rows.append({"year": year, "return_pct": ret, "max_dd_pct": dd})
    return pd.DataFrame(rows)


def main():
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")

    hodl_ret = (df_5m["close"].iloc[-1] / df_5m["close"].iloc[0] - 1) * 100
    hodl_yb = hodl_yearly(df_5m)

    long_params = ScalpV2Params(
        ema_pullback=63, rsi_period=28, rsi_threshold=30,
        ema_fast=63, ema_slow=300, confluence_threshold=6,
    )
    short_params = ScalpV2Params(
        ema_pullback=100, rsi_period=32, rsi_threshold=25,
        ema_fast=20, ema_slow=100, confluence_threshold=8,
    )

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

    long_pos = build_positions(
        el.values, xl.values,
        np.zeros(len(el), dtype=bool), np.zeros(len(el), dtype=bool),
    )
    short_pos = build_positions(
        np.zeros(len(es), dtype=bool), np.zeros(len(es), dtype=bool),
        es.values, xs.values,
    )
    combined = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)

    print(f"{'='*80}")
    print(f"  Full Allocation + Risk Management vs HODL ({hodl_ret:+,.1f}%)")
    print(f"{'='*80}")

    # Baseline: no risk management
    from src.backtest.engine import run_backtest
    r_base = run_backtest(df, combined, leverage=1)
    print(f"\n  Baseline (no risk mgmt): {r_base.total_return_pct:>+8.1f}%  Sharpe: {r_base.sharpe:.2f}  MaxDD: {r_base.max_drawdown_pct:.1f}%")

    # Test equity curve lookbacks
    print(f"\n  Equity curve half-sizing tests:")
    print(f"  {'Config':<25} {'Total':>8} {'Sharpe':>7} {'MaxDD':>7}")
    print(f"  {'─'*25} {'─'*8} {'─'*7} {'─'*7}")
    print(f"  {'HODL':<25} {hodl_ret:>+7.1f}%   0.27  -77.4%")
    print(f"  {'No filter':<25} {r_base.total_return_pct:>+7.1f}% {r_base.sharpe:>6.2f}  {r_base.max_drawdown_pct:>6.1f}%")

    best = None
    best_score = -999

    for eq_lb in [500, 1000, 2000, 5000]:
        r = run_with_equity_curve(df, combined, eq_lookback=eq_lb, eq_scale=0.5)
        yb = yearly_breakdown(r)
        years_str = "  ".join(f"{int(row['year'])}:{row['return_pct']:>+5.0f}%" for _, row in yb.iterrows())

        # Score: total return that beats HODL + improved risk metrics
        score = r.sharpe
        if score > best_score:
            best_score = score
            best = (eq_lb, r)

        print(f"  {'EQ('+str(eq_lb)+')':<25} {r.total_return_pct:>+7.1f}% {r.sharpe:>6.2f}  {r.max_drawdown_pct:>6.1f}%")
        print(f"  {'':25} {years_str}")

    # Best config detailed
    eq_lb, r_best = best
    print(f"\n{'='*80}")
    print(f"  Best: Full alloc + EQ({eq_lb}) — BTCUSDT 5m")
    print(f"{'='*80}")

    print(f"\n  Strategy:  {r_best.total_return_pct:>+8.1f}%  Sharpe: {r_best.sharpe:.2f}  MaxDD: {r_best.max_drawdown_pct:.1f}%  Trades: {r_best.num_trades}")
    print(f"  HODL:      {hodl_ret:>+8.1f}%  Sharpe: 0.27   MaxDD: -77.4%  Trades: 0")
    beats = r_best.total_return_pct > hodl_ret

    print(f"\n  {'Year':<6} {'HODL':>9} {'HDD':>7} {'Strat':>9} {'SDD':>7} {'Winner':>8}")
    print(f"  {'─'*6} {'─'*9} {'─'*7} {'─'*9} {'─'*7} {'─'*8}")

    yb_best = yearly_breakdown(r_best)
    strat_wins = 0
    for _, hrow in hodl_yb.iterrows():
        yr = int(hrow["year"])
        h_ret = hrow["return_pct"]
        h_dd = hrow["max_dd_pct"]
        srow = yb_best[yb_best["year"] == yr]
        if len(srow) > 0:
            s_ret = srow.iloc[0]["return_pct"]
            s_dd = srow.iloc[0]["max_dd_pct"]
            winner = "STRAT" if s_ret > h_ret else "HODL"
            if s_ret > h_ret:
                strat_wins += 1
            print(f"  {yr:<6} {h_ret:>+8.1f}% {h_dd:>6.1f}% {s_ret:>+8.1f}% {s_dd:>6.1f}% {winner:>8}")

    total_years = len(hodl_yb)
    print(f"\n  Strategy wins {strat_wins}/{total_years} years vs HODL")
    print(f"  Total: Strategy {'BEATS' if beats else 'loses to'} HODL ({r_best.total_return_pct:+,.1f}% vs {hodl_ret:+,.1f}%)")
    print(f"  Risk-adjusted: Strategy Sharpe {r_best.sharpe:.2f} vs HODL 0.27 ({r_best.sharpe/0.27:.1f}x better)")

    # Leverage scaling
    print(f"\n  Leverage scaling:")
    for lev in [1, 2, 3]:
        r = run_with_equity_curve(df, combined, leverage=lev, eq_lookback=eq_lb, eq_scale=0.5)
        yb = yearly_breakdown(r)
        years_str = "  ".join(f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb.iterrows())
        beats_str = "BEATS" if r.total_return_pct > hodl_ret else "loses"
        print(f"    {lev}x: {r.total_return_pct:>+10,.1f}%  MaxDD={r.max_drawdown_pct:.1f}%  Sharpe={r.sharpe:.2f}  {beats_str}")
        print(f"       {years_str}")

    print()


if __name__ == "__main__":
    main()
