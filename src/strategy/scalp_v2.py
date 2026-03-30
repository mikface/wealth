"""ScalpV2 Strategy - long+short multi-timeframe trend scalping."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.indicators.technical import (
    adx,
    bearish_engulfing,
    bearish_pin_bar,
    bullish_engulfing,
    bullish_pin_bar,
    ema,
    inside_bar_breakdown,
    inside_bar_breakout,
    rsi,
)


@dataclass
class ScalpV2Params:
    """All tunable parameters."""
    # 4h trend filter
    ema_4h: int = 21
    adx_period: int = 14
    adx_min: int = 25

    # Entry timeframe indicators
    ema_pullback: int = 63
    rsi_period: int = 42
    rsi_threshold: float = 40   # long: RSI < this, short: RSI > (100-this)

    # Exit EMAs
    ema_fast: int = 15
    ema_slow: int = 39

    # Confluence
    confluence_threshold: int = 5


class ScalpV2:
    """
    Long: 4h uptrend + pullback + bullish candle pattern.
    Short: 4h downtrend + rally + bearish candle pattern.
    Exit: EMA cross against position direction.
    """

    def __init__(self, params: ScalpV2Params | None = None):
        self.p = params or ScalpV2Params()

    def prepare_data(
        self, df_entry: pd.DataFrame, df_4h: pd.DataFrame
    ) -> pd.DataFrame:
        """Add all indicators and align 4h trend data."""
        df = df_entry.copy()
        p = self.p

        # ── Entry-TF indicators ─────────────────────────────────────
        df["ema_pb"] = ema(df["close"], p.ema_pullback)
        df["ema_fast"] = ema(df["close"], p.ema_fast)
        df["ema_slow"] = ema(df["close"], p.ema_slow)
        df["rsi"] = rsi(df["close"], p.rsi_period)

        # Bullish patterns
        df["bull_engulf"] = bullish_engulfing(df)
        df["bull_pin"] = bullish_pin_bar(df)
        df["bull_inside"] = inside_bar_breakout(df)

        # Bearish patterns
        df["bear_engulf"] = bearish_engulfing(df)
        df["bear_pin"] = bearish_pin_bar(df)
        df["bear_inside"] = inside_bar_breakdown(df)

        # ── 4h indicators ───────────────────────────────────────────
        df_4h = df_4h.copy()
        df_4h["ema_4h"] = ema(df_4h["close"], p.ema_4h)
        adx_4h = adx(df_4h, p.adx_period)
        df_4h["adx_4h"] = adx_4h["adx"]
        df_4h["close_4h"] = df_4h["close"]

        # ── Multi-timeframe alignment (prevent lookahead) ───────────
        df_4h_aligned = df_4h[["ema_4h", "adx_4h", "close_4h"]].copy()
        df_4h_aligned.index = df_4h_aligned.index + pd.Timedelta(hours=4)

        if df.index.dtype != df_4h_aligned.index.dtype:
            df_4h_aligned.index = df_4h_aligned.index.as_unit(df.index.unit)

        df = pd.merge_asof(
            df, df_4h_aligned,
            left_index=True, right_index=True, direction="backward",
        )

        return df

    def generate_signals(self, df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        """Return (entry_long, exit_long, entry_short, exit_short)."""
        p = self.p
        rsi_short_threshold = 100 - p.rsi_threshold

        # ── LONG confluence ─────────────────────────────────────────
        long_conf = (
            2 * (df["close_4h"] > df["ema_4h"]).astype(np.int8)
            + 1 * (df["adx_4h"] >= p.adx_min).astype(np.int8)
            + 1 * (df["rsi"] < p.rsi_threshold).astype(np.int8)
            + 1 * (df["close"] < df["ema_pb"]).astype(np.int8)
            + 2 * df["bull_engulf"].astype(np.int8)
            + 2 * df["bull_pin"].astype(np.int8)
            + 2 * df["bull_inside"].astype(np.int8)
        )
        long_pb = (df["rsi"] < p.rsi_threshold) | (df["close"] < df["ema_pb"])
        long_candle = df["bull_engulf"] | df["bull_pin"] | df["bull_inside"]

        entry_long = (long_conf >= p.confluence_threshold) & long_pb & long_candle

        # Exit long: EMA cross
        exit_long = (df["ema_fast"] < df["ema_slow"]) & (
            df["ema_fast"].shift(1) >= df["ema_slow"].shift(1)
        )

        # ── SHORT confluence (mirror) ───────────────────────────────
        short_conf = (
            2 * (df["close_4h"] < df["ema_4h"]).astype(np.int8)
            + 1 * (df["adx_4h"] >= p.adx_min).astype(np.int8)
            + 1 * (df["rsi"] > rsi_short_threshold).astype(np.int8)
            + 1 * (df["close"] > df["ema_pb"]).astype(np.int8)
            + 2 * df["bear_engulf"].astype(np.int8)
            + 2 * df["bear_pin"].astype(np.int8)
            + 2 * df["bear_inside"].astype(np.int8)
        )
        short_pb = (df["rsi"] > rsi_short_threshold) | (df["close"] > df["ema_pb"])
        short_candle = df["bear_engulf"] | df["bear_pin"] | df["bear_inside"]

        entry_short = (short_conf >= p.confluence_threshold) & short_pb & short_candle

        # Exit short: EMA cross
        exit_short = (df["ema_fast"] > df["ema_slow"]) & (
            df["ema_fast"].shift(1) <= df["ema_slow"].shift(1)
        )

        return entry_long, exit_long, entry_short, exit_short


def build_positions(
    entry_long: np.ndarray,
    exit_long: np.ndarray,
    entry_short: np.ndarray,
    exit_short: np.ndarray,
) -> np.ndarray:
    """Build position array: +1=long, -1=short, 0=flat."""
    n = len(entry_long)
    pos = np.zeros(n, dtype=np.int8)
    state = 0  # 0=flat, 1=long, -1=short
    for i in range(n):
        if state == 1:
            if exit_long[i]:
                state = 0
            else:
                pos[i] = 1
        elif state == -1:
            if exit_short[i]:
                state = 0
            else:
                pos[i] = -1
        else:  # flat
            if entry_long[i]:
                state = 1
                pos[i] = 1
            elif entry_short[i]:
                state = -1
                pos[i] = -1
    return pos
