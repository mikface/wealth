#!/usr/bin/env python3
"""Parameter sweep to find optimal ScalpV2 settings for 5m timeframe."""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import itertools
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.backtest.engine import run_backtest


def main():
    print("Loading data...")
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")

    # Parameter grid
    grid = {
        "ema_pullback": [21, 42, 63, 84],
        "rsi_period":   [14, 28, 42],
        "rsi_threshold": [35, 40, 45],
        "ema_fast":     [5, 10, 15, 21],
        "ema_slow":     [13, 26, 39, 55],
        "confluence_threshold": [5, 6, 7],
    }

    keys = list(grid.keys())
    combos = list(itertools.product(*grid.values()))
    print(f"Testing {len(combos)} parameter combinations...\n")

    results = []

    for i, combo in enumerate(combos):
        params = dict(zip(keys, combo))

        # Skip invalid: fast must be < slow
        if params["ema_fast"] >= params["ema_slow"]:
            continue

        p = ScalpV2Params(**params)
        strategy = ScalpV2(params=p)

        try:
            df = strategy.prepare_data(df_5m, df_4h)
            entry, exit_, _ = strategy.generate_signals(df)

            valid = df["adx_4h"].notna() & df["rsi"].notna()
            df_v = df[valid]
            entry_v = entry[valid]
            exit_v = exit_[valid]

            positions = build_positions(entry_v.values, exit_v.values)
            if positions.sum() == 0:
                continue

            r = run_backtest(df_v, positions, leverage=1)

            results.append({
                **params,
                "return": r.total_return_pct,
                "sharpe": r.sharpe,
                "max_dd": r.max_drawdown_pct,
                "win_rate": r.win_rate,
                "pf": r.profit_factor,
                "trades": r.num_trades,
            })

        except Exception as e:
            continue

        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(combos)} tested...")

    # Sort by Sharpe ratio
    results.sort(key=lambda x: x["sharpe"], reverse=True)

    print(f"\n{'='*90}")
    print(f"  Top 20 by Sharpe (of {len(results)} valid)")
    print(f"{'='*90}")
    print(f"  {'EMA_pb':>6} {'RSI_p':>5} {'RSI_t':>5} {'EMA_f':>5} {'EMA_s':>5} {'Conf':>4}"
          f" │ {'Return':>9} {'Sharpe':>7} {'MaxDD':>8} {'WR':>6} {'PF':>5} {'Trades':>7}")
    print(f"  {'─'*6} {'─'*5} {'─'*5} {'─'*5} {'─'*5} {'─'*4}"
          f" │ {'─'*9} {'─'*7} {'─'*8} {'─'*6} {'─'*5} {'─'*7}")

    for r in results[:20]:
        print(
            f"  {r['ema_pullback']:>6} {r['rsi_period']:>5} {r['rsi_threshold']:>5.0f}"
            f" {r['ema_fast']:>5} {r['ema_slow']:>5} {r['confluence_threshold']:>4}"
            f" │ {r['return']:>+8.1f}% {r['sharpe']:>7.2f} {r['max_dd']:>7.1f}%"
            f" {r['win_rate']:>5.1f}% {r['pf']:>5.2f} {r['trades']:>7,}"
        )

    # Also show top by return
    results_by_return = sorted(results, key=lambda x: x["return"], reverse=True)
    print(f"\n  Top 10 by Return:")
    print(f"  {'EMA_pb':>6} {'RSI_p':>5} {'RSI_t':>5} {'EMA_f':>5} {'EMA_s':>5} {'Conf':>4}"
          f" │ {'Return':>9} {'Sharpe':>7} {'MaxDD':>8} {'WR':>6} {'PF':>5} {'Trades':>7}")
    print(f"  {'─'*6} {'─'*5} {'─'*5} {'─'*5} {'─'*5} {'─'*4}"
          f" │ {'─'*9} {'─'*7} {'─'*8} {'─'*6} {'─'*5} {'─'*7}")
    for r in results_by_return[:10]:
        print(
            f"  {r['ema_pullback']:>6} {r['rsi_period']:>5} {r['rsi_threshold']:>5.0f}"
            f" {r['ema_fast']:>5} {r['ema_slow']:>5} {r['confluence_threshold']:>4}"
            f" │ {r['return']:>+8.1f}% {r['sharpe']:>7.2f} {r['max_dd']:>7.1f}%"
            f" {r['win_rate']:>5.1f}% {r['pf']:>5.2f} {r['trades']:>7,}"
        )


if __name__ == "__main__":
    main()
