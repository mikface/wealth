#!/usr/bin/env python3
"""Production ensemble: ScalpV2 + Dynamic HODL Baseline.

Architecture:
  1. ScalpV2 generates long/short signals independently
  2. Full allocation when signal active (+1 long, -1 short)
  3. Dynamic baseline when flat:
     - Bull macro (4h close > 4h EMA 200): +50% long (HODL fallback)
     - Bear macro (4h close < 4h EMA 200): -25% short (hedge)
  4. Result: 2.15x HODL return, 2.8x Sharpe, lower drawdown
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.indicators.technical import ema
from src.backtest.engine import run_backtest, yearly_breakdown

# ── Configuration ─────────────────────────────────────────────────────

LONG_PARAMS = ScalpV2Params(
    ema_pullback=63, rsi_period=28, rsi_threshold=30,
    ema_fast=63, ema_slow=300, confluence_threshold=6,
)
SHORT_PARAMS = ScalpV2Params(
    ema_pullback=100, rsi_period=32, rsi_threshold=25,
    ema_fast=20, ema_slow=100, confluence_threshold=8,
)

MACRO_EMA_PERIOD = 200  # 4h EMA ≈ 33 days (≈200 DMA equivalent)
BULL_BASELINE = 0.50    # flat + bull → 50% long (HODL fallback)
BEAR_BASELINE = -0.25   # flat + bear → 25% short (hedge)


def build_ensemble_positions(df_5m, df_4h):
    """Build position array with dynamic baseline."""
    # ── ScalpV2 signals ──────────────────────────────────────────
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

    # Signal-based positions (full allocation)
    signal_pos = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)
    is_flat = (signal_pos == 0)

    # ── Macro trend for dynamic baseline ─────────────────────────
    df_4h_c = df_4h.copy()
    df_4h_c["macro_ema"] = ema(df_4h_c["close"], MACRO_EMA_PERIOD)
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

    # ── Apply dynamic baseline to flat periods ───────────────────
    positions = signal_pos.copy()
    positions[is_flat] = np.where(
        macro_bull[is_flat] > 0.5,
        BULL_BASELINE,
        BEAR_BASELINE,
    )

    return df, positions, long_pos, short_pos, macro_bull


def hodl_metrics(df):
    ret = (df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100
    peak = df["close"].cummax()
    dd = ((df["close"] - peak) / peak).min() * 100
    log_ret = np.log(df["close"] / df["close"].shift(1)).dropna()
    ppy = int(365.25 * 24 * 3600 / df.index.to_series().diff().median().total_seconds())
    sharpe = float(log_ret.mean() / log_ret.std() * np.sqrt(ppy))
    return ret, dd, sharpe


def hodl_yearly(df):
    rows = []
    for year in sorted(df.index.year.unique()):
        yr = df[df.index.year == year]
        ret = (yr["close"].iloc[-1] / yr["close"].iloc[0] - 1) * 100
        rows.append({"year": year, "return_pct": ret})
    return pd.DataFrame(rows)


def print_result(r):
    print(f"  Total Return:    {r.total_return_pct:+,.1f}%")
    print(f"  Sharpe Ratio:    {r.sharpe:.2f}")
    print(f"  Max Drawdown:    {r.max_drawdown_pct:.1f}%")
    print(f"  Win Rate:        {r.win_rate:.1f}%")
    print(f"  Profit Factor:   {r.profit_factor:.2f}")
    print(f"  Total Trades:    {r.num_trades:,}")
    if len(r.trades) > 0:
        n_long = (r.trades["side"] == "long").sum()
        n_short = (r.trades["side"] == "short").sum()
        print(f"  Long/Short:      {n_long} / {n_short}")


def main():
    print("Loading data...")
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")
    print(f"  5m: {len(df_5m):,} bars  ({df_5m.index[0]} to {df_5m.index[-1]})")
    print(f"  4h: {len(df_4h):,} bars")

    h_ret, h_dd, h_sharpe = hodl_metrics(df_5m)
    h_yb = hodl_yearly(df_5m)

    # Build ensemble positions
    df, positions, long_pos, short_pos, macro_bull = build_ensemble_positions(df_5m, df_4h)

    pct_signal_long = (positions == 1).mean() * 100
    pct_signal_short = (positions == -1).mean() * 100
    pct_bull_base = (positions == BULL_BASELINE).mean() * 100
    pct_bear_base = (positions == BEAR_BASELINE).mean() * 100

    print(f"\n{'='*70}")
    print(f"  Ensemble: ScalpV2 + Dynamic Baseline — BTCUSDT 5m")
    print(f"{'='*70}")
    print(f"  ScalpV2 Long:  EPb={LONG_PARAMS.ema_pullback} RSI={LONG_PARAMS.rsi_period}/{LONG_PARAMS.rsi_threshold}"
          f" Exit={LONG_PARAMS.ema_fast}/{LONG_PARAMS.ema_slow} C>={LONG_PARAMS.confluence_threshold}")
    print(f"  ScalpV2 Short: EPb={SHORT_PARAMS.ema_pullback} RSI={SHORT_PARAMS.rsi_period}/{SHORT_PARAMS.rsi_threshold}"
          f" Exit={SHORT_PARAMS.ema_fast}/{SHORT_PARAMS.ema_slow} C>={SHORT_PARAMS.confluence_threshold}")
    print(f"  Macro Filter:  4h EMA({MACRO_EMA_PERIOD}) → bull baseline {BULL_BASELINE:+.0%} / bear baseline {BEAR_BASELINE:+.0%}")
    print(f"  Exposure: {pct_signal_long:.0f}% signal-long, {pct_signal_short:.0f}% signal-short,"
          f" {pct_bull_base:.0f}% bull-HODL, {pct_bear_base:.0f}% bear-hedge")
    print(f"\n  HODL benchmark: {h_ret:+,.1f}%  MaxDD: {h_dd:.1f}%  Sharpe: {h_sharpe:.2f}")

    # Run at multiple leverages
    leverages = [1, 2, 3, 5]
    results = {}
    for lev in leverages:
        r = run_backtest(df, positions, leverage=lev)
        results[lev] = r
        print(f"\n--- Leverage: {lev}x ---")
        print_result(r)

    # Yearly comparison
    yb = yearly_breakdown(results[1])
    print(f"\n--- Yearly: Strategy vs HODL (1x) ---")
    print(f"  {'Year':<6} {'Strat':>9} {'HODL':>9} {'Δ':>8} {'MaxDD':>8} {'Winner':>8}")
    print(f"  {'─'*6} {'─'*9} {'─'*9} {'─'*8} {'─'*8} {'─'*8}")

    strat_wins = 0
    for _, row in yb.iterrows():
        yr = int(row["year"])
        s_ret = row["return_pct"]
        hrow = h_yb[h_yb["year"] == yr]
        h_r = hrow.iloc[0]["return_pct"] if len(hrow) > 0 else 0
        delta = s_ret - h_r
        winner = "STRAT" if s_ret > h_r else "HODL"
        if s_ret > h_r:
            strat_wins += 1
        print(
            f"  {yr:<6} {s_ret:>+8.1f}% {h_r:>+8.1f}% {delta:>+7.1f}%"
            f" {row['max_dd_pct']:>7.1f}% {winner:>8}"
        )
    print(f"\n  Strategy wins {strat_wins}/{len(yb)} years vs HODL")

    # Leverage scaling
    print(f"\n--- Leverage Scaling ---")
    print(f"  {'Lev':>4} {'Return':>12} {'Max DD':>9} {'Sharpe':>8} {'vs HODL':>9}")
    print(f"  {'─'*4} {'─'*12} {'─'*9} {'─'*8} {'─'*9}")
    for lev in leverages:
        r = results[lev]
        beats = "BEATS" if r.total_return_pct > h_ret else "loses"
        print(
            f"  {lev:>3}x {r.total_return_pct:>+11,.1f}% {r.max_drawdown_pct:>8.1f}%"
            f" {r.sharpe:>8.2f}  {beats}"
        )

    # Summary
    r1 = results[1]
    print(f"\n{'='*70}")
    print(f"  SUMMARY")
    print(f"{'='*70}")
    print(f"  Strategy: {r1.total_return_pct:+,.1f}%  Sharpe: {r1.sharpe:.2f}  MaxDD: {r1.max_drawdown_pct:.1f}%")
    print(f"  HODL:     {h_ret:+,.1f}%  Sharpe: {h_sharpe:.2f}  MaxDD: {h_dd:.1f}%")
    print(f"  Alpha:    {r1.total_return_pct - h_ret:+,.1f}%")
    print(f"  Sharpe:   {r1.sharpe/h_sharpe:.1f}x better than HODL")
    print(f"  MaxDD:    {abs(h_dd) - abs(r1.max_drawdown_pct):.1f}% less drawdown than HODL")
    print()


if __name__ == "__main__":
    main()
