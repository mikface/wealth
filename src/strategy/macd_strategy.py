"""MACD Strategy: crossover below/above zero line + 200 EMA trend filter.

Rules (from the video):
  LONG:  MACD crosses above Signal BELOW zero line + price > EMA(200)
  SHORT: MACD crosses below Signal ABOVE zero line + price < EMA(200)
  EXIT:  Stop loss below EMA(200) OR 1.5:1 TP ratio
         (for backtest: use MACD reverse cross as exit)

Enhancement: support/resistance confirmation (price at key level).
"""

import numpy as np
import pandas as pd
from src.indicators.technical import ema


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """Compute MACD line, signal line, and histogram."""
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def build_macd_signals(df: pd.DataFrame, df_4h: pd.DataFrame = None,
                        fast: int = 12, slow: int = 26, signal_period: int = 9,
                        ema_trend: int = 200, use_4h_trend: bool = True):
    """Generate MACD crossover signals with trend filter.

    Args:
        df: 5m OHLCV data
        df_4h: 4h OHLCV for trend filter (if use_4h_trend)
        fast/slow/signal_period: MACD parameters
        ema_trend: EMA period for trend filter
        use_4h_trend: if True, use 4h EMA for trend; if False, use entry TF
    """
    close = df["close"]

    # MACD on entry timeframe
    macd_line, signal_line, histogram = macd(close, fast, slow, signal_period)

    # Crossover detection
    cross_up = (macd_line > signal_line) & (macd_line.shift(1) <= signal_line.shift(1))
    cross_down = (macd_line < signal_line) & (macd_line.shift(1) >= signal_line.shift(1))

    # Zero line condition
    below_zero = macd_line < 0
    above_zero = macd_line > 0

    # Trend filter
    if use_4h_trend and df_4h is not None:
        df_4h_c = df_4h.copy()
        df_4h_c["trend_ema"] = ema(df_4h_c["close"], ema_trend)
        df_4h_c["trend_bull"] = df_4h_c["close"] > df_4h_c["trend_ema"]

        trend_df = df_4h_c[["trend_bull"]].copy()
        trend_df.index = trend_df.index + pd.Timedelta(hours=4)  # anti-lookahead
        if df.index.dtype != trend_df.index.dtype:
            trend_df.index = trend_df.index.as_unit(df.index.unit)

        aligned = pd.merge_asof(
            df[["close"]], trend_df,
            left_index=True, right_index=True, direction="backward",
        )
        trend_bull = aligned["trend_bull"].fillna(False)
    else:
        trend_ema = ema(close, ema_trend)
        trend_bull = close > trend_ema

    # Entry signals
    entry_long = cross_up & below_zero & trend_bull
    entry_short = cross_down & above_zero & ~trend_bull

    # Exit: reverse MACD cross
    exit_long = cross_down
    exit_short = cross_up

    return entry_long, exit_long, entry_short, exit_short, macd_line, signal_line


def build_macd_positions(entry_long, exit_long, entry_short, exit_short):
    """Build position array from MACD signals."""
    n = len(entry_long)
    pos = np.zeros(n, dtype=np.int8)
    state = 0

    el = entry_long.values if hasattr(entry_long, 'values') else entry_long
    xl = exit_long.values if hasattr(exit_long, 'values') else exit_long
    es = entry_short.values if hasattr(entry_short, 'values') else entry_short
    xs = exit_short.values if hasattr(exit_short, 'values') else exit_short

    for i in range(n):
        if state == 1:
            if xl[i]:
                state = 0
            else:
                pos[i] = 1
        elif state == -1:
            if xs[i]:
                state = 0
            else:
                pos[i] = -1
        else:
            if el[i]:
                state = 1
                pos[i] = 1
            elif es[i]:
                state = -1
                pos[i] = -1
    return pos
