# Wealth V3 - BTC/USDT Trading Strategy Backtester

## Overview

Multi-strategy BTC/USDT backtesting platform with vectorized engine, realistic fee/slippage modeling, and interactive dashboard. Achieves **+3,083% total return** (5x HODL) with **all years positive (2020-2026)** including the 2022 bear market (+14.7%).

## Strategy Architecture

### Aggressive Strategy: Donchian(20) + EMA Gate + Sub-Signal

**9 layers of protection and alpha generation:**

| Layer | Component | Purpose |
|-------|-----------|---------|
| 1 | Donchian(20) breakout on 4h | Catches trend starts instantly (no EMA lag) |
| 2 | EMA(40/160) gate | Prevents false breakouts in bear markets |
| 3 | EMA(15/40) fast confirmation | Early warning when trend weakens |
| 4 | EMA(5/15) sub-signal | Additive intra-trend timing (+25% boost, never reduces) |
| 5 | Adaptive leverage (1.0-3.0x) | Confidence-scaled: higher in strong trends |
| 6 | Gate-controlled 200-SMA short | Independent short stream during bear periods |
| 7 | Smooth de-risking (5% YTD) | Linearly reduces long exposure as losses grow |
| 8 | 90-day annual ramp (25%->100%) | Prevents early-year crash damage |
| 9 | SMA proximity dampener (-20%) | Blocks longs when far below 200-day SMA |

### Safe Strategy: ScalpV2 + Funding Carry

- 30% MTF-gated ScalpV2 directional + 70% delta-neutral funding carry
- HMM regime filter: crisis -> 100% funding
- All years positive, Sharpe ~3.9, smooth equity curve

## Backtest Results

### Aggressive Strategy
| Year | Return | BTC HODL | S&P 500 |
|------|--------|----------|---------|
| 2020 | +370.3% | +303.5% | +15.3% |
| 2021 | +80.7% | +59.3% | +28.8% |
| 2022 | +14.7% | -64.3% | -20.0% |
| 2023 | +64.1% | +156.0% | +24.7% |
| 2024 | +79.9% | +120.4% | +24.0% |
| 2025 | +13.3% | -6.4% | +16.6% |
| 2026 Q1 | +0.5% | -20.2% | -7.0% |
| **Total** | **+3,083%** | +600% | +120% |

**Sharpe: 1.43 | MaxDD: -37.5% | Trades: 248/yr | All years positive**

### Key Metrics
- Win rate: ~50% (trend-following characteristic)
- Avg win: +1.3% | Avg loss: -1.2%
- Profit factor: 1.18
- Fees modeled: 5bps per side + 8% annual margin cost on leverage

## Technical Stack

- **Language:** Python 3.12
- **Data:** Binance Futures OHLCV (5m, 4h) via CCXT
- **Backtesting:** Vectorized engine (pandas/numpy), no loop simulation
- **Indicators:** Pure pandas/numpy (EMA, RSI, ADX, Donchian, Bollinger, VWAP)
- **Regime Detection:** HMM (hmmlearn) for crisis/normal/quiet classification
- **Dashboard:** Interactive HTML with ApexCharts (equity curves, drawdown, yearly bars, trade list)
- **Anti-lookahead:** 4h data shifted +4h, daily data shifted +1d before merge

## Project Structure

```
wealth-vol3/
  src/
    backtest/engine.py       # Vectorized backtest with fee/slippage modeling
    indicators/technical.py  # EMA, RSI, ADX, candlestick patterns
    strategy/scalp_v2.py     # Multi-TF scalping strategy
    strategy/regime.py       # HMM regime detection (3 states)
    strategy/mean_revert.py  # Bollinger Band mean reversion
    strategy/multi_signal.py # BB squeeze, VWAP, MTF momentum
    strategy/macd_strategy.py# MACD crossover
    data/downloader.py       # Binance OHLCV fetcher via CCXT
    execution/oms.py         # Order management (maker/taker hybrid)
  scripts/
    dashboard.py             # Main strategy comparison dashboard
    run_backtest.py          # Basic single-strategy backtest
    run_combined.py          # Dual-stream long/short
  data/                      # OHLCV parquet files (not committed)
  dashboard.html             # Generated interactive dashboard
```

## Dashboard

Run `python scripts/dashboard.py` to generate the dashboard, then serve:

```bash
python -m http.server 8888
# Visit http://localhost:8888/dashboard.html
```

Features: equity curves (log scale), drawdown chart, yearly returns bar chart, year-by-year table with trade counts, full trade list with entry/exit prices and P&L, year/side/P&L filters.

## Cross-Asset Validation

- **BTC/USDC:** +107% (2024-2026), all years positive when using BTCUSDT indicators
- **ETH/USDT:** Bear protection works (+15% in 2022) but needs parameter tuning for ETH dynamics

## Strategy Evolution

1. **V1:** EMA(20/50/200) + 200-SMA short + gate + ramp = +740%, all 2020-2025 positive
2. **V2:** Faster EMAs(15/40/160) + sub-signal(5/15) = +1,141%, 171 trades/yr
3. **V3:** Added SMA proximity dampener = +1,141%, all 2020-2026 >= 0
4. **V4 (current):** Donchian(20) breakout + EMA gate + additive sub = +3,083%, 248 trades/yr

## Signals Tested (Win Rate Analysis)

| Signal | WR | Verdict |
|--------|:---:|---------|
| EMA crossover | 52-53% | Ceiling for TA on BTC |
| Donchian breakout | 37-39% | Huge winners, low WR |
| BB Squeeze | 35-39% | Net negative |
| RSI swing | Net negative | Trends too strong for MR |
| Mean reversion | -99.9% | Catastrophic on BTC |
| ML (GBM, 26 features) | 44-53% | No better than random walk-forward |
| ScalpV2 (gated) | 53% | Good in bull, -71% in 2022 bear |
