#!/usr/bin/env python3
"""Test equity curve position sizing: reduce exposure during drawdowns."""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.backtest.engine import BacktestResult, _extract_trades, _sharpe, _max_drawdown, _periods_per_year, yearly_breakdown


def run_equity_curve_backtest(
    df: pd.DataFrame,
    long_pos: np.ndarray,
    short_pos: np.ndarray,
    leverage: int = 1,
    fee_rate: float = 0.0004,
    slippage: float = 0.0001,
    initial_capital: float = 10_000,
    eq_lookback: int = 500,
    eq_mode: str = "half",  # "half" = reduce to 50%, "off" = stop trading
) -> BacktestResult:
    """Dual-stream backtest with equity curve position sizing.

    When equity is below its SMA(eq_lookback), reduce position by half or go flat.
    """
    price_ret = df["close"].pct_change().fillna(0).values
    cost_per_change = (fee_rate + slippage) * leverage

    lpos = long_pos.astype(np.float64)
    spos = short_pos.astype(np.float64)
    n = len(df)

    # Bar-by-bar simulation with equity curve gating
    equity = np.zeros(n)
    equity[0] = initial_capital
    net_ret = np.zeros(n)
    scale = np.ones(n)

    for i in range(1, n):
        # Check equity curve: are we below SMA?
        if i >= eq_lookback:
            eq_sma = np.mean(equity[i - eq_lookback:i])
            if equity[i - 1] < eq_sma:
                if eq_mode == "half":
                    scale[i] = 0.5
                elif eq_mode == "off":
                    scale[i] = 0.0
                else:
                    scale[i] = 1.0
            else:
                scale[i] = 1.0
        else:
            scale[i] = 1.0

        # Long stream return
        l_ret = lpos[i - 1] * price_ret[i] * leverage
        l_cost = abs(lpos[i] - lpos[i - 1]) * cost_per_change

        # Short stream return
        s_ret = spos[i - 1] * price_ret[i] * leverage
        s_cost = abs(spos[i] - spos[i - 1]) * cost_per_change

        # Combined return with scaling
        bar_ret = scale[i] * (0.5 * (l_ret - l_cost) + 0.5 * (s_ret - s_cost))
        net_ret[i] = bar_ret
        equity[i] = equity[i - 1] * (1 + bar_ret)

    equity_s = pd.Series(equity, index=df.index)
    net_ret_s = pd.Series(net_ret, index=df.index)

    # Trade extraction (from full position arrays, not scaled)
    combined_pos = pd.Series(lpos, index=df.index)
    combined_pos[spos != 0] = spos[spos != 0]
    trades = _extract_trades(df, combined_pos, leverage, fee_rate, slippage)

    total_return_pct = (equity[-1] / initial_capital - 1) * 100
    sharpe = _sharpe(net_ret_s, periods_per_year=_periods_per_year(df))
    max_dd = _max_drawdown(equity_s)

    if len(trades) > 0:
        win_rate = (trades["net_return_pct"] > 0).mean() * 100
        gross_profit = trades.loc[trades["net_return_pct"] > 0, "net_return_pct"].sum()
        gross_loss = trades.loc[trades["net_return_pct"] < 0, "net_return_pct"].abs().sum()
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
    else:
        win_rate = 0.0
        profit_factor = 0.0

    return BacktestResult(
        equity=equity_s, returns=net_ret_s, trades=trades,
        total_return_pct=total_return_pct, sharpe=sharpe,
        max_drawdown_pct=max_dd, win_rate=win_rate,
        profit_factor=profit_factor, num_trades=len(trades),
        leverage=leverage,
    )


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

    # Build positions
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

    from src.backtest.engine import run_dual_backtest
    r_base = run_dual_backtest(df, long_pos, short_pos, leverage=1)
    yb_base = yearly_breakdown(r_base)

    print(f"\n{'='*75}")
    print(f"  Equity Curve Stop Test — ScalpV2 Dual-Stream 5m")
    print(f"{'='*75}")

    print(f"\n  Baseline:")
    print(f"    Total: {r_base.total_return_pct:>+8.1f}%  Sharpe: {r_base.sharpe:.2f}"
          f"  MaxDD: {r_base.max_drawdown_pct:.1f}%")
    years_str = "  ".join(f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb_base.iterrows())
    print(f"    {years_str}")

    # Test equity curve stop with different lookbacks and modes
    for mode in ["half", "off"]:
        print(f"\n  --- Mode: {mode} (reduce to {'50%' if mode == 'half' else '0%'} below equity SMA) ---")
        for lookback in [200, 500, 1000, 2000, 5000, 10000]:
            hours = lookback * 5 / 60
            days = hours / 24
            r = run_equity_curve_backtest(
                df, long_pos, short_pos,
                leverage=1, eq_lookback=lookback, eq_mode=mode,
            )
            yb = yearly_breakdown(r)
            years_str = "  ".join(f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb.iterrows())
            print(f"\n  SMA({lookback}) ≈ {days:.0f} days:")
            print(f"    Total: {r.total_return_pct:>+8.1f}%  Sharpe: {r.sharpe:.2f}"
                  f"  MaxDD: {r.max_drawdown_pct:.1f}%")
            print(f"    {years_str}")


if __name__ == "__main__":
    main()
