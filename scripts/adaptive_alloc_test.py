#!/usr/bin/env python3
"""Test adaptive long/short allocation based on macro trend."""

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


def run_adaptive_backtest(
    df, long_pos, short_pos,
    macro_bull, macro_bear,
    leverage=1, fee_rate=0.0004, slippage=0.0001,
    initial_capital=10_000,
    bull_long_wt=0.7, bull_short_wt=0.3,
    bear_long_wt=0.3, bear_short_wt=0.7,
    neutral_long_wt=0.5, neutral_short_wt=0.5,
    eq_lookback=0, eq_scale=0.5,
):
    """Dual-stream with adaptive weights based on macro trend."""
    price_ret = df["close"].pct_change().fillna(0).values
    cost_per_change = (fee_rate + slippage) * leverage

    lpos = long_pos.astype(np.float64)
    spos = short_pos.astype(np.float64)
    n = len(df)

    equity = np.zeros(n)
    equity[0] = initial_capital
    net_ret = np.zeros(n)

    for i in range(1, n):
        # Determine allocation weights
        if macro_bull[i]:
            lw, sw = bull_long_wt, bull_short_wt
        elif macro_bear[i]:
            lw, sw = bear_long_wt, bear_short_wt
        else:
            lw, sw = neutral_long_wt, neutral_short_wt

        # Equity curve scaling
        scale = 1.0
        if eq_lookback > 0 and i >= eq_lookback:
            eq_sma = np.mean(equity[i - eq_lookback:i])
            if equity[i - 1] < eq_sma:
                scale = eq_scale

        l_ret = lpos[i - 1] * price_ret[i] * leverage
        l_cost = abs(lpos[i] - lpos[i - 1]) * cost_per_change
        s_ret = spos[i - 1] * price_ret[i] * leverage
        s_cost = abs(spos[i] - spos[i - 1]) * cost_per_change

        bar_ret = scale * (lw * (l_ret - l_cost) + sw * (s_ret - s_cost))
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

    # First: show long-only and short-only performance per year
    print(f"\n{'='*70}")
    print(f"  Individual Stream Performance (1x)")
    print(f"{'='*70}")

    from src.backtest.engine import run_backtest
    r_long = run_backtest(df, long_pos, leverage=1)
    r_short = run_backtest(df, short_pos, leverage=1)
    r_dual = run_dual_backtest(df, long_pos, short_pos, leverage=1)

    yb_l = yearly_breakdown(r_long)
    yb_s = yearly_breakdown(r_short)
    yb_d = yearly_breakdown(r_dual)

    print(f"\n  {'Year':<6} {'Long-only':>10} {'Short-only':>11} {'Dual 50/50':>11}")
    print(f"  {'─'*6} {'─'*10} {'─'*11} {'─'*11}")
    for _, row_d in yb_d.iterrows():
        yr = int(row_d["year"])
        ret_l = yb_l[yb_l["year"] == yr].iloc[0]["return_pct"] if yr in yb_l["year"].values else 0
        ret_s = yb_s[yb_s["year"] == yr].iloc[0]["return_pct"] if yr in yb_s["year"].values else 0
        ret_d = row_d["return_pct"]
        print(f"  {yr:<6} {ret_l:>+9.1f}% {ret_s:>+10.1f}% {ret_d:>+10.1f}%")

    print(f"\n  {'Total':<6} {r_long.total_return_pct:>+9.1f}% {r_short.total_return_pct:>+10.1f}% {r_dual.total_return_pct:>+10.1f}%")
    print(f"  {'MaxDD':<6} {r_long.max_drawdown_pct:>9.1f}% {r_short.max_drawdown_pct:>10.1f}% {r_dual.max_drawdown_pct:>10.1f}%")
    print(f"  {'Sharpe':<6} {r_long.sharpe:>9.2f}  {r_short.sharpe:>10.2f}  {r_dual.sharpe:>10.2f}")

    # Compute macro trend
    for macro_p in [100, 200]:
        df_4h_c = df_4h.copy()
        df_4h_c["macro_ema"] = ema(df_4h_c["close"], macro_p)

        macro_df = pd.DataFrame({
            "macro_bull": (df_4h_c["close"] > df_4h_c["macro_ema"]).astype(int),
            "macro_bear": (df_4h_c["close"] < df_4h_c["macro_ema"]).astype(int),
        }, index=df_4h_c.index)
        macro_df.index = macro_df.index + pd.Timedelta(hours=4)
        if df.index.dtype != macro_df.index.dtype:
            macro_df.index = macro_df.index.as_unit(df.index.unit)

        aligned = pd.merge_asof(
            df[["close"]], macro_df,
            left_index=True, right_index=True, direction="backward",
        )
        mb = aligned["macro_bull"].fillna(0).values.astype(bool)
        mbear = aligned["macro_bear"].fillna(0).values.astype(bool)

        print(f"\n{'='*70}")
        print(f"  Adaptive Allocation Tests — Macro EMA({macro_p})")
        print(f"{'='*70}")

        configs = [
            ("50/50 fixed (baseline)", 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
            ("60/40 bull, 40/60 bear", 0.6, 0.4, 0.4, 0.6, 0.5, 0.5),
            ("70/30 bull, 30/70 bear", 0.7, 0.3, 0.3, 0.7, 0.5, 0.5),
            ("80/20 bull, 20/80 bear", 0.8, 0.2, 0.2, 0.8, 0.5, 0.5),
            ("90/10 bull, 10/90 bear", 0.9, 0.1, 0.1, 0.9, 0.5, 0.5),
            ("100/0 bull, 0/100 bear", 1.0, 0.0, 0.0, 1.0, 0.5, 0.5),
        ]

        for label, bl, bs, brl, brs, nl, ns in configs:
            r = run_adaptive_backtest(
                df, long_pos, short_pos, mb, mbear,
                bull_long_wt=bl, bull_short_wt=bs,
                bear_long_wt=brl, bear_short_wt=brs,
                neutral_long_wt=nl, neutral_short_wt=ns,
            )
            yb = yearly_breakdown(r)
            min_yr = yb["return_pct"].min() if len(yb) > 0 else -999
            years_str = "  ".join(f"{int(row['year'])}:{row['return_pct']:>+5.0f}%" for _, row in yb.iterrows())
            print(f"\n  {label}:")
            print(f"    Tot={r.total_return_pct:>+7.1f}% Sh={r.sharpe:.2f} DD={r.max_drawdown_pct:.1f}% MinYr={min_yr:>+.1f}%")
            print(f"    {years_str}")

        # Best combo: adaptive + equity curve
        print(f"\n{'='*70}")
        print(f"  Best combo: Adaptive + Equity Curve (Macro EMA {macro_p})")
        print(f"{'='*70}")

        for bl, bs, brl, brs in [(0.7, 0.3, 0.3, 0.7), (0.8, 0.2, 0.2, 0.8)]:
            for eq_lb in [0, 1000]:
                label = f"  {int(bl*100)}/{int(bs*100)} bull, {int(brl*100)}/{int(brs*100)} bear"
                if eq_lb > 0:
                    label += f" + EQ({eq_lb})"

                r = run_adaptive_backtest(
                    df, long_pos, short_pos, mb, mbear,
                    bull_long_wt=bl, bull_short_wt=bs,
                    bear_long_wt=brl, bear_short_wt=brs,
                    eq_lookback=eq_lb, eq_scale=0.5,
                )
                yb = yearly_breakdown(r)
                min_yr = yb["return_pct"].min() if len(yb) > 0 else -999
                years_str = "  ".join(f"{int(row['year'])}:{row['return_pct']:>+5.0f}%" for _, row in yb.iterrows())
                print(f"\n  {label}:")
                print(f"    Tot={r.total_return_pct:>+7.1f}% Sh={r.sharpe:.2f} DD={r.max_drawdown_pct:.1f}% MinYr={min_yr:>+.1f}%")
                print(f"    {years_str}")


if __name__ == "__main__":
    main()
