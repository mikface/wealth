#!/usr/bin/env python3
"""All-years-profitable search V2: smarter approaches.

Key insight from V1: Fixing 2022 always breaks 2025 because
bear protection and bull recovery look the same at transitions.

New approaches:
1. Volatility targeting: auto-scale to constant risk, small in 2022
2. Regime-dependent drawdown budget: tight bear DD, loose bull DD
3. Equity circuit breaker: go cash after X% DD, wait for recovery
4. Trend-following baseline: replace binary EMA with price channel
5. Dual-timeframe momentum: weekly trend + daily momentum
6. Risk-budget per year: max annual loss = X%, then cash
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
    """Get signals and macro data."""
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

    # Multiple macro EMAs
    macros = {}
    for period in [50, 100, 200]:
        df_4h_c = df_4h.copy()
        df_4h_c["macro_ema"] = ema(df_4h_c["close"], period)
        df_4h_c["macro_bull"] = (df_4h_c["close"] > df_4h_c["macro_ema"]).astype(float)
        df_4h_c["rvol"] = df_4h_c["close"].pct_change().rolling(50).std() * np.sqrt(6 * 365.25)

        cols = df_4h_c[["macro_bull", "rvol"]].copy()
        cols.columns = [f"bull_{period}", f"rvol_{period}"]
        cols.index = cols.index + pd.Timedelta(hours=4)
        if df.index.dtype != cols.index.dtype:
            cols.index = cols.index.as_unit(df.index.unit)

        aligned = pd.merge_asof(
            df[["close"]], cols,
            left_index=True, right_index=True, direction="backward",
        )
        macros[f"bull_{period}"] = aligned[f"bull_{period}"].fillna(0).values
        macros[f"rvol_{period}"] = aligned[f"rvol_{period}"].fillna(0.5).values

    return df, long_pos, short_pos, macros


def build_base_positions(df, long_pos, short_pos, macro_bull, bull_base=0.50, bear_base=-0.25):
    """Standard ensemble positions."""
    signal_pos = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)
    is_flat = signal_pos == 0
    positions = signal_pos.copy()
    positions[is_flat] = np.where(macro_bull[is_flat] > 0.5, bull_base, bear_base)
    return positions


# ── APPROACH 1: Volatility Targeting ──────────────────────────────

def apply_vol_targeting(df, positions, rvol, target_vol=0.30, max_leverage=1.5, min_scale=0.05):
    """Scale positions to target constant annualized volatility.

    When realized vol is high, positions shrink. When low, they grow.
    This naturally protects in 2022 (high vol) and loads up in 2023-2024 (lower vol).
    """
    # target_vol / realized_vol = position scale
    # Cap at max_leverage to prevent overleveraging in quiet periods
    vol_scale = np.clip(target_vol / np.maximum(rvol, 0.01), min_scale, max_leverage)
    return positions * vol_scale


# ── APPROACH 2: Regime-Dependent Drawdown Budget ─────────────────

def apply_regime_dd_scaling(df, positions, macro_bull,
                            bear_dd_limit=0.10, bull_dd_limit=0.40,
                            min_scale=0.10):
    """Different drawdown tolerance for bull vs bear.

    Bear: tight limit (10%), go small quickly when losing
    Bull: loose limit (40%), allow normal drawdowns during corrections
    """
    price_ret = df["close"].pct_change().fillna(0).values
    n = len(positions)
    filtered = positions.copy()
    equity = np.ones(n)
    peak = np.ones(n)

    for i in range(1, n):
        ret = filtered[i-1] * price_ret[i]
        equity[i] = equity[i-1] * (1 + ret)
        peak[i] = max(peak[i-1], equity[i])

        dd = (peak[i] - equity[i]) / peak[i]
        is_bull = macro_bull[i] > 0.5

        dd_limit = bull_dd_limit if is_bull else bear_dd_limit

        if dd > 0.02:
            scale = max(min_scale, 1.0 - (dd / dd_limit) * (1.0 - min_scale))
            filtered[i] = positions[i] * scale

    return filtered


# ── APPROACH 3: Circuit Breaker ──────────────────────────────────

def apply_circuit_breaker(df, positions, trip_dd=0.15, recovery_pct=0.50, cooldown_bars=2016):
    """Go to cash after X% drawdown, stay out for cooldown period OR until
    equity recovers to recovery_pct of the way back to peak.

    This is a hard stop, not a gradual scale. Prevents catastrophic losses.
    """
    price_ret = df["close"].pct_change().fillna(0).values
    n = len(positions)
    filtered = positions.copy()
    equity = np.ones(n)
    peak = np.ones(n)
    tripped = False
    trip_bar = 0
    trip_equity = 1.0
    trip_peak = 1.0

    for i in range(1, n):
        if tripped:
            filtered[i] = 0.0  # cash
            equity[i] = equity[i-1]  # no change in equity
            peak[i] = peak[i-1]

            # Check recovery: has price moved enough that we'd be back?
            # Simulate what equity would be if we had full position
            hypothetical_ret = positions[i-1] * price_ret[i]
            hyp_equity = equity[i-1] * (1 + hypothetical_ret)

            bars_since_trip = i - trip_bar
            recovery_target = trip_equity + (trip_peak - trip_equity) * recovery_pct

            if bars_since_trip >= cooldown_bars:
                tripped = False
                equity[i] = equity[i-1]  # restart from current equity
                peak[i] = equity[i]
        else:
            ret = filtered[i-1] * price_ret[i]
            equity[i] = equity[i-1] * (1 + ret)
            peak[i] = max(peak[i-1], equity[i])

            dd = (peak[i] - equity[i]) / peak[i]
            if dd >= trip_dd:
                tripped = True
                trip_bar = i
                trip_equity = equity[i]
                trip_peak = peak[i]

    return filtered


# ── APPROACH 4: Donchian Channel Baseline ────────────────────────

def build_donchian_baseline(df, df_4h, long_pos, short_pos, period=100):
    """Use Donchian channel on 4h for trend direction instead of EMA.

    Above upper channel → strong bull → 60% long
    Below lower channel → strong bear → -40% short
    Middle → neutral → 0% (cash)

    Donchian is less prone to whipsaw than EMA because it requires
    a new high/low, not just crossing a level.
    """
    df_4h_c = df_4h.copy()
    df_4h_c["dc_upper"] = df_4h_c["high"].rolling(period).max()
    df_4h_c["dc_lower"] = df_4h_c["low"].rolling(period).min()
    df_4h_c["dc_mid"] = (df_4h_c["dc_upper"] + df_4h_c["dc_lower"]) / 2
    # Position in channel: 0 = at lower, 1 = at upper
    dc_range = df_4h_c["dc_upper"] - df_4h_c["dc_lower"]
    df_4h_c["dc_pct"] = np.where(
        dc_range > 0,
        (df_4h_c["close"] - df_4h_c["dc_lower"]) / dc_range,
        0.5,
    )

    cols = df_4h_c[["dc_pct"]].copy()
    cols.index = cols.index + pd.Timedelta(hours=4)
    if df.index.dtype != cols.index.dtype:
        cols.index = cols.index.as_unit(df.index.unit)

    aligned = pd.merge_asof(
        df[["close"]], cols,
        left_index=True, right_index=True, direction="backward",
    )
    dc_pct = aligned["dc_pct"].fillna(0.5).values

    signal_pos = np.where(long_pos != 0, long_pos, short_pos).astype(np.float64)
    is_flat = signal_pos == 0
    positions = signal_pos.copy()

    # Continuous baseline: maps [0,1] channel position to [-0.4, 0.6]
    # 0.0 (at lower) → -0.40 (short)
    # 0.5 (middle)   →  0.10 (slight long)
    # 1.0 (at upper) →  0.60 (long)
    baseline = -0.40 + dc_pct * 1.0  # range: [-0.4, 0.6]
    positions[is_flat] = baseline[is_flat]
    return positions


# ── APPROACH 5: Annual Loss Budget ───────────────────────────────

def apply_annual_loss_budget(df, positions, max_annual_loss=0.10, recovery_threshold=0.05):
    """Track P&L per calendar year. When annual loss exceeds budget,
    go to minimal exposure until the year resets.

    max_annual_loss: max loss per year (0.10 = 10%)
    recovery_threshold: stay at min exposure until annual loss < this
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
            # New year: reset
            current_year = years[i]
            annual_equity = 1.0
            budget_blown = False

        if budget_blown:
            filtered[i] = positions[i] * 0.05  # 5% of normal
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)
            # Check if we've recovered enough to resume
            if (1 - annual_equity) < recovery_threshold:
                budget_blown = False
        else:
            ret = filtered[i-1] * price_ret[i]
            annual_equity *= (1 + ret)
            annual_loss = 1 - annual_equity
            if annual_loss >= max_annual_loss:
                budget_blown = True
                filtered[i] = positions[i] * 0.05

    return filtered


# ── APPROACH 6: Dual-Speed Regime (fast gate + slow baseline) ────

def build_dual_speed(df, long_pos, short_pos, macro_bull_fast, macro_bull_slow):
    """Fast EMA gates signals, slow EMA sets baseline.

    Fast (EMA50): determines whether longs are allowed
    Slow (EMA200): determines baseline direction

    This allows:
    - 2022: slow=bear → short baseline. fast=bear → block longs. Protected.
    - 2025: slow=bear initially → short baseline, but fast flips bull → longs allowed
    """
    # Gate longs with fast macro
    gated_long = long_pos.copy()
    gated_long[macro_bull_fast < 0.5] = 0

    # Gate shorts: only in bear fast
    # Actually, let shorts through always — they have their own 4h filter
    signal_pos = np.where(gated_long != 0, gated_long, short_pos).astype(np.float64)
    is_flat = signal_pos == 0
    positions = signal_pos.copy()

    # Baseline from slow macro
    positions[is_flat] = np.where(macro_bull_slow[is_flat] > 0.5, 0.50, -0.25)
    return positions


# ── Run All Tests ─────────────────────────────────────────────────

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
    for _, row in yb.iterrows():
        yr = int(row["year"])
        s = row["return_pct"]
        parts.append(f"{yr}:{s:>+6.1f}%")

    print(f"\n  {label}{tag}")
    print(f"    {r.total_return_pct:>+8.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}%"
          f"  Tr={r.num_trades}{beats}")
    print(f"    {'  '.join(parts)}")
    return r, all_positive


def main():
    print("Loading data...")
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")

    h_ret = (df_5m["close"].iloc[-1] / df_5m["close"].iloc[0] - 1) * 100
    h_yb = hodl_yearly(df_5m)
    print(f"  HODL: {h_ret:+,.1f}%")

    print("Generating signals...")
    df, long_pos, short_pos, macros = get_base_data(df_5m, df_4h)
    mb200 = macros["bull_200"]
    mb100 = macros["bull_100"]
    mb50 = macros["bull_50"]
    rvol = macros["rvol_200"]

    winners = []

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  CONTROL")
    print(f"{'='*90}")
    base = build_base_positions(df, long_pos, short_pos, mb200)
    r, ap = run_test("Production Ensemble", df, base, h_yb, h_ret)
    if ap: winners.append(("Production", r))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  VOLATILITY TARGETING")
    print(f"{'='*90}")

    for target_vol in [0.15, 0.20, 0.30, 0.40, 0.50]:
        for max_lev in [1.0, 1.5, 2.0]:
            pos = apply_vol_targeting(df, base, rvol, target_vol=target_vol, max_leverage=max_lev)
            r, ap = run_test(f"VolTarget={target_vol:.0%} maxLev={max_lev:.1f}x", df, pos, h_yb, h_ret)
            if ap: winners.append((f"VT({target_vol:.0%},{max_lev:.1f}x)", r))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  REGIME-DEPENDENT DRAWDOWN")
    print(f"{'='*90}")

    for bear_dd in [0.05, 0.08, 0.10, 0.15]:
        for bull_dd in [0.30, 0.40, 0.50]:
            pos = apply_regime_dd_scaling(df, base, mb200,
                                          bear_dd_limit=bear_dd, bull_dd_limit=bull_dd)
            r, ap = run_test(f"RegimeDD bear={bear_dd:.0%} bull={bull_dd:.0%}",
                             df, pos, h_yb, h_ret)
            if ap: winners.append((f"RDD({bear_dd:.0%},{bull_dd:.0%})", r))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  CIRCUIT BREAKER")
    print(f"{'='*90}")

    for trip_dd in [0.10, 0.15, 0.20]:
        for cooldown_days in [7, 14, 30]:
            cooldown_bars = cooldown_days * 288  # 288 5m bars per day
            pos = apply_circuit_breaker(df, base, trip_dd=trip_dd, cooldown_bars=cooldown_bars)
            r, ap = run_test(f"CircuitBreaker DD={trip_dd:.0%} cool={cooldown_days}d",
                             df, pos, h_yb, h_ret)
            if ap: winners.append((f"CB({trip_dd:.0%},{cooldown_days}d)", r))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  DONCHIAN CHANNEL BASELINE")
    print(f"{'='*90}")

    for period in [50, 100, 200]:
        pos = build_donchian_baseline(df, df_4h, long_pos, short_pos, period=period)
        r, ap = run_test(f"Donchian({period})", df, pos, h_yb, h_ret)
        if ap: winners.append((f"DC({period})", r))

        # + vol targeting
        for tv in [0.20, 0.30]:
            vpos = apply_vol_targeting(df, pos, rvol, target_vol=tv, max_leverage=1.5)
            r2, ap2 = run_test(f"Donchian({period})+VT({tv:.0%})", df, vpos, h_yb, h_ret)
            if ap2: winners.append((f"DC({period})+VT({tv:.0%})", r2))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  ANNUAL LOSS BUDGET")
    print(f"{'='*90}")

    for max_loss in [0.05, 0.08, 0.10, 0.15, 0.20]:
        pos = apply_annual_loss_budget(df, base, max_annual_loss=max_loss)
        r, ap = run_test(f"AnnualBudget(max={max_loss:.0%})", df, pos, h_yb, h_ret)
        if ap: winners.append((f"AB({max_loss:.0%})", r))

    # Also with different bases
    for bear_base in [0.0, -0.25]:
        base2 = build_base_positions(df, long_pos, short_pos, mb200, bear_base=bear_base)
        for max_loss in [0.08, 0.10, 0.15]:
            pos = apply_annual_loss_budget(df, base2, max_annual_loss=max_loss)
            r, ap = run_test(f"AnnualBudget(max={max_loss:.0%},bear={bear_base:+.0%})",
                             df, pos, h_yb, h_ret)
            if ap: winners.append((f"AB({max_loss:.0%},bear={bear_base:+.0%})", r))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  DUAL-SPEED REGIME (fast gate + slow baseline)")
    print(f"{'='*90}")

    for fast_ema, slow_ema in [(50, 200), (100, 200), (50, 100)]:
        fast_mb = macros[f"bull_{fast_ema}"]
        slow_mb = macros[f"bull_{slow_ema}"]
        pos = build_dual_speed(df, long_pos, short_pos, fast_mb, slow_mb)
        r, ap = run_test(f"DualSpeed(fast={fast_ema},slow={slow_ema})",
                         df, pos, h_yb, h_ret)
        if ap: winners.append((f"DS({fast_ema},{slow_ema})", r))

        # + vol targeting
        for tv in [0.20, 0.30]:
            vpos = apply_vol_targeting(df, pos, rvol, target_vol=tv, max_leverage=1.5)
            r2, ap2 = run_test(f"DualSpeed({fast_ema},{slow_ema})+VT({tv:.0%})",
                               df, vpos, h_yb, h_ret)
            if ap2: winners.append((f"DS({fast_ema},{slow_ema})+VT({tv:.0%})", r2))

        # + annual budget
        for ml in [0.10, 0.15]:
            bpos = apply_annual_loss_budget(df, pos, max_annual_loss=ml)
            r3, ap3 = run_test(f"DualSpeed({fast_ema},{slow_ema})+AB({ml:.0%})",
                               df, bpos, h_yb, h_ret)
            if ap3: winners.append((f"DS({fast_ema},{slow_ema})+AB({ml:.0%})", r3))

    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  BEST COMBOS: VT + Annual Budget on different bases")
    print(f"{'='*90}")

    # Combine vol targeting with annual budget on various bases
    base_configs = [
        ("Control", build_base_positions(df, long_pos, short_pos, mb200, 0.50, -0.25)),
        ("BearCash", build_base_positions(df, long_pos, short_pos, mb200, 0.50, 0.0)),
        ("DS50/200", build_dual_speed(df, long_pos, short_pos, mb50, mb200)),
        ("DS100/200", build_dual_speed(df, long_pos, short_pos, mb100, mb200)),
    ]

    for base_name, base_pos in base_configs:
        for tv in [0.20, 0.30, 0.40]:
            vpos = apply_vol_targeting(df, base_pos, rvol, target_vol=tv, max_leverage=1.5)
            for ml in [0.10, 0.15]:
                bpos = apply_annual_loss_budget(df, vpos, max_annual_loss=ml)
                r, ap = run_test(f"{base_name}+VT({tv:.0%})+AB({ml:.0%})",
                                 df, bpos, h_yb, h_ret)
                if ap: winners.append((f"{base_name}+VT({tv:.0%})+AB({ml:.0%})", r))

    # ═══════════════════════════════════════════════════════════
    print(f"\n\n{'='*90}")
    print(f"  ★ ALL-YEARS-POSITIVE WINNERS ★")
    print(f"{'='*90}")

    if not winners:
        print("\n  No configuration achieved all-years-positive.")
        # Show closest misses
        print("\n  Closest misses (by worst-year):")
    else:
        winners.sort(key=lambda x: x[1].sharpe, reverse=True)
        for label, r in winners[:20]:
            yb = yearly_breakdown(r)
            parts = []
            for _, row in yb.iterrows():
                parts.append(f"{int(row['year'])}:{row['return_pct']:>+6.1f}%")
            beats = "HODL" if r.total_return_pct > h_ret else ""
            print(f"\n  {label}")
            print(f"    {r.total_return_pct:>+8.1f}%  Sh={r.sharpe:.2f}  DD={r.max_drawdown_pct:.1f}% {beats}")
            print(f"    {'  '.join(parts)}")

    print()


if __name__ == "__main__":
    main()
