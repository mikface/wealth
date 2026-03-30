#!/usr/bin/env python3
"""Stress test: realistic friction modeling for live deployment.

Tests:
  1. Slippage sensitivity (1bp to 10bp per side)
  2. Baseline churn cost analysis
  3. Maker vs Taker fee modeling
  4. Worst-case scenario (high vol = wider spreads)
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.indicators.technical import ema
from src.backtest.engine import (
    BacktestResult, _extract_trades, _sharpe, _max_drawdown,
    _periods_per_year, yearly_breakdown,
)


def build_production_positions(df_5m, df_4h):
    """Build the production ensemble positions."""
    LONG_PARAMS = ScalpV2Params(
        ema_pullback=63, rsi_period=28, rsi_threshold=30,
        ema_fast=63, ema_slow=300, confluence_threshold=6,
    )
    SHORT_PARAMS = ScalpV2Params(
        ema_pullback=100, rsi_period=32, rsi_threshold=25,
        ema_fast=20, ema_slow=100, confluence_threshold=8,
    )

    long_strat = ScalpV2(params=LONG_PARAMS)
    df_long = long_strat.prepare_data(df_5m, df_4h)
    el, xl, _, _ = long_strat.generate_signals(df_long)

    short_strat = ScalpV2(params=SHORT_PARAMS)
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

    signal_pos = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)
    is_flat = (signal_pos == 0)

    # Macro baseline
    df_4h_c = df_4h.copy()
    df_4h_c["macro_ema"] = ema(df_4h_c["close"], 200)
    df_4h_c["macro_bull"] = (df_4h_c["close"] > df_4h_c["macro_ema"]).astype(float)
    macro_df = df_4h_c[["macro_bull"]].copy()
    macro_df.index = macro_df.index + pd.Timedelta(hours=4)
    if df.index.dtype != macro_df.index.dtype:
        macro_df.index = macro_df.index.as_unit(df.index.unit)
    aligned = pd.merge_asof(
        df[["close"]], macro_df,
        left_index=True, right_index=True, direction="backward",
    )
    macro_bull = aligned["macro_bull"].fillna(0).values

    positions = signal_pos.copy()
    positions[is_flat] = np.where(macro_bull[is_flat] > 0.5, 0.50, -0.25)

    return df, positions


def run_friction_backtest(
    df, positions, leverage=1,
    fee_rate=0.0004, base_slippage=0.0001,
    vol_adjusted_slippage=False,
    initial_capital=10_000,
):
    """Backtest with configurable friction.

    If vol_adjusted_slippage=True, slippage scales with realized volatility
    (wider spreads during high vol periods).
    """
    price_ret = df["close"].pct_change().fillna(0).values
    pos = positions.astype(np.float64)
    n = len(df)

    # Compute realized volatility for vol-adjusted slippage
    if vol_adjusted_slippage:
        log_ret = np.log(df["close"] / df["close"].shift(1)).fillna(0).values
        # Rolling 12-bar (1 hour) realized vol
        vol = pd.Series(log_ret).rolling(12).std().fillna(0).values
        median_vol = np.median(vol[vol > 0]) if (vol > 0).any() else 1e-6
        # Slippage multiplier: 1x at median vol, up to 5x at extreme vol
        vol_mult = np.clip(vol / median_vol, 0.5, 5.0)
    else:
        vol_mult = np.ones(n)

    equity = np.zeros(n)
    equity[0] = initial_capital
    net_ret = np.zeros(n)
    total_costs = 0.0

    for i in range(1, n):
        pos_change = abs(pos[i] - pos[i - 1])

        # Cost = fee + slippage (vol-adjusted)
        slip = base_slippage * vol_mult[i]
        cost = pos_change * (fee_rate + slip) * leverage

        bar_ret = pos[i - 1] * price_ret[i] * leverage - cost
        net_ret[i] = bar_ret
        equity[i] = equity[i - 1] * (1 + bar_ret)
        total_costs += cost

    equity_s = pd.Series(equity, index=df.index)
    net_ret_s = pd.Series(net_ret, index=df.index)
    pos_s = pd.Series(pos, index=df.index)
    trades = _extract_trades(df, pos_s, leverage, fee_rate, base_slippage)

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
    ), total_costs


def fmt_yearly(r):
    yb = yearly_breakdown(r)
    return "  ".join(f"{int(row['year'])}:{row['return_pct']:>+6.1f}%" for _, row in yb.iterrows())


def main():
    print("Loading data...")
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")
    df, positions = build_production_positions(df_5m, df_4h)

    hodl_ret = (df_5m["close"].iloc[-1] / df_5m["close"].iloc[0] - 1) * 100
    pos_s = pd.Series(positions, index=df.index)
    pos_changes = pos_s.diff().fillna(0).abs()
    n_changes = (pos_changes > 0).sum()
    total_turnover = pos_changes.sum()

    print(f"\n{'='*85}")
    print(f"  STRESS TEST: Live Trading Friction Analysis")
    print(f"{'='*85}")
    print(f"  HODL benchmark: {hodl_ret:+,.1f}%")

    # ── 1. Position Change Analysis ──────────────────────────────
    print(f"\n  ┌─ POSITION CHANGE ANALYSIS ─────────────────────────────────────")
    print(f"  │  Total bars: {len(df):,}")
    print(f"  │  Bars with position change: {n_changes:,} ({n_changes/len(df)*100:.1f}%)")
    print(f"  │  Total turnover: {total_turnover:,.1f} (sum of |Δposition|)")
    print(f"  │")

    # Categorize position changes
    small = (pos_changes > 0) & (pos_changes <= 0.25)
    medium = (pos_changes > 0.25) & (pos_changes <= 0.5)
    large = (pos_changes > 0.5) & (pos_changes <= 1.0)
    huge = pos_changes > 1.0

    print(f"  │  Change size distribution:")
    print(f"  │    Small  (≤25%):  {small.sum():>6,} events, {pos_changes[small].sum():>8.1f} turnover")
    print(f"  │    Medium (25-50%): {medium.sum():>6,} events, {pos_changes[medium].sum():>8.1f} turnover")
    print(f"  │    Large  (50-100%):{large.sum():>6,} events, {pos_changes[large].sum():>8.1f} turnover")
    print(f"  │    Huge   (>100%):  {huge.sum():>6,} events, {pos_changes[huge].sum():>8.1f} turnover")
    print(f"  │")

    # Baseline flips (the expensive ones)
    baseline_flips = pos_changes[pos_changes >= 0.75]
    print(f"  │  Baseline flips (≥75% swing): {len(baseline_flips):,} events")
    if len(baseline_flips) > 0:
        print(f"  │    Average swing size: {baseline_flips.mean():.2f}")
        print(f"  │    Total turnover from flips: {baseline_flips.sum():.1f}")
        # Cost of baseline flips at different slippage levels
        for slip_bps in [1, 3, 5, 10]:
            flip_cost_pct = baseline_flips.sum() * (0.0004 + slip_bps / 10000) * 100
            print(f"  │    Cost at {slip_bps}bp slippage: {flip_cost_pct:.2f}% of capital")
    print(f"  └──────────────────────────────────────────────────────────────────")

    # ── 2. Slippage Sensitivity ──────────────────────────────────
    print(f"\n  ┌─ SLIPPAGE SENSITIVITY (fixed fee = 4bp taker) ──────────────────")
    print(f"  │  {'Slippage':>10} {'Total':>10} {'Sharpe':>8} {'MaxDD':>8} {'Costs':>10} {'vs HODL':>9}")
    print(f"  │  {'─'*10} {'─'*10} {'─'*8} {'─'*8} {'─'*10} {'─'*9}")

    for slip_bps in [0, 1, 2, 3, 5, 7, 10, 15, 20]:
        slip = slip_bps / 10000
        r, costs = run_friction_backtest(df, positions, fee_rate=0.0004, base_slippage=slip)
        beats = "BEATS" if r.total_return_pct > hodl_ret else "loses"
        print(f"  │  {slip_bps:>7}bp {r.total_return_pct:>+9.1f}% {r.sharpe:>7.2f}  {r.max_drawdown_pct:>7.1f}% {costs*100:>9.2f}% {beats:>9}")

    print(f"  └──────────────────────────────────────────────────────────────────")

    # ── 3. Fee Structure Sensitivity ─────────────────────────────
    print(f"\n  ┌─ FEE STRUCTURE SENSITIVITY (fixed slippage = 1bp) ──────────────")
    print(f"  │  {'Fee':>12} {'Total':>10} {'Sharpe':>8} {'Scenario':>30}")
    print(f"  │  {'─'*12} {'─'*10} {'─'*8} {'─'*30}")

    fee_scenarios = [
        (0.0000, "Zero fee (impossible)"),
        (0.0002, "Maker fee (0.02% Binance VIP)"),
        (0.0004, "Taker fee (0.04% Binance base)"),
        (0.0006, "High taker (0.06% some exchanges)"),
        (0.0010, "Worst case (0.10%)"),
    ]
    for fee, label in fee_scenarios:
        r, _ = run_friction_backtest(df, positions, fee_rate=fee, base_slippage=0.0001)
        print(f"  │  {fee*10000:>8.1f}bp {r.total_return_pct:>+9.1f}% {r.sharpe:>7.2f}  {label:>30}")

    print(f"  └──────────────────────────────────────────────────────────────────")

    # ── 4. Volatility-Adjusted Slippage ──────────────────────────
    print(f"\n  ┌─ VOLATILITY-ADJUSTED SLIPPAGE (spreads widen in crashes) ───────")
    print(f"  │  Base slip × vol_mult (0.5x to 5x based on realized vol)")
    print(f"  │")
    print(f"  │  {'Base Slip':>10} {'Fixed':>10} {'Vol-Adj':>10} {'Diff':>8}")
    print(f"  │  {'─'*10} {'─'*10} {'─'*10} {'─'*8}")

    for slip_bps in [1, 2, 3, 5]:
        slip = slip_bps / 10000
        r_fixed, _ = run_friction_backtest(df, positions, fee_rate=0.0004, base_slippage=slip, vol_adjusted_slippage=False)
        r_vol, _ = run_friction_backtest(df, positions, fee_rate=0.0004, base_slippage=slip, vol_adjusted_slippage=True)
        diff = r_vol.total_return_pct - r_fixed.total_return_pct
        print(f"  │  {slip_bps:>7}bp {r_fixed.total_return_pct:>+9.1f}% {r_vol.total_return_pct:>+9.1f}% {diff:>+7.1f}%")

    print(f"  └──────────────────────────────────────────────────────────────────")

    # ── 5. Realistic Scenario Analysis ───────────────────────────
    print(f"\n  ┌─ REALISTIC SCENARIOS ──────────────────────────────────────────")

    scenarios = [
        ("Optimistic (maker + low slip)", 0.0002, 0.0001, False),
        ("Current model (taker + 1bp)", 0.0004, 0.0001, False),
        ("Conservative (taker + 3bp)", 0.0004, 0.0003, False),
        ("Conservative + vol-adj", 0.0004, 0.0003, True),
        ("Pessimistic (taker + 5bp)", 0.0004, 0.0005, False),
        ("Pessimistic + vol-adj", 0.0004, 0.0005, True),
        ("Worst case (high fee + 10bp + vol)", 0.0006, 0.0010, True),
    ]

    for label, fee, slip, vol_adj in scenarios:
        r, costs = run_friction_backtest(
            df, positions, fee_rate=fee, base_slippage=slip,
            vol_adjusted_slippage=vol_adj,
        )
        yb = yearly_breakdown(r)
        beats = "BEATS" if r.total_return_pct > hodl_ret else "loses"
        years_str = "  ".join(f"{int(row['year'])}:{row['return_pct']:>+5.0f}%" for _, row in yb.iterrows())

        print(f"  │")
        print(f"  │  {label}:")
        print(f"  │    {r.total_return_pct:>+8.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}%  Costs={costs*100:.1f}%  {beats}")
        print(f"  │    {years_str}")

    print(f"  └──────────────────────────────────────────────────────────────────")

    # ── 6. Break-Even Analysis ───────────────────────────────────
    print(f"\n  ┌─ BREAK-EVEN ANALYSIS ─────────────────────────────────────────")
    print(f"  │  At what friction level does the strategy stop beating HODL?")
    print(f"  │")

    # Binary search for break-even slippage (at 4bp taker fee)
    lo, hi = 0.0, 0.01
    for _ in range(20):
        mid = (lo + hi) / 2
        r, _ = run_friction_backtest(df, positions, fee_rate=0.0004, base_slippage=mid)
        if r.total_return_pct > hodl_ret:
            lo = mid
        else:
            hi = mid
    breakeven_slip = (lo + hi) / 2 * 10000

    print(f"  │  Break-even slippage (vs HODL): {breakeven_slip:.1f}bp per side")
    print(f"  │  That's {breakeven_slip:.1f}bp slippage + 4bp fee = {breakeven_slip + 4:.1f}bp total cost per side")
    print(f"  │")

    # Break-even total cost (fee + slippage combined)
    lo, hi = 0.0, 0.01
    for _ in range(20):
        mid = (lo + hi) / 2
        r, _ = run_friction_backtest(df, positions, fee_rate=mid, base_slippage=0)
        if r.total_return_pct > hodl_ret:
            lo = mid
        else:
            hi = mid
    breakeven_total = (lo + hi) / 2 * 10000

    print(f"  │  Break-even total cost: {breakeven_total:.1f}bp per side")
    print(f"  │  Binance futures taker: 4bp → leaves {breakeven_total - 4:.1f}bp margin for slippage")
    print(f"  │")

    # Sharpe break-even (where Sharpe drops below HODL's 0.27)
    lo, hi = 0.0, 0.01
    for _ in range(20):
        mid = (lo + hi) / 2
        r, _ = run_friction_backtest(df, positions, fee_rate=0.0004, base_slippage=mid)
        if r.sharpe > 0.27:
            lo = mid
        else:
            hi = mid
    sharpe_breakeven = (lo + hi) / 2 * 10000

    print(f"  │  Sharpe break-even (vs HODL 0.27): {sharpe_breakeven:.1f}bp slippage")
    print(f"  └──────────────────────────────────────────────────────────────────")

    print()


if __name__ == "__main__":
    main()
