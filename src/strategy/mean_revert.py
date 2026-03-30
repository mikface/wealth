"""Mean-Reversion Strategy for ranging/choppy markets."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.indicators.technical import ema, rsi


@dataclass
class MeanRevertParams:
    """Tunable parameters for mean-reversion."""
    # Bollinger Band
    bb_period: int = 40
    bb_std: float = 2.0

    # RSI for confirmation
    rsi_period: int = 14
    rsi_oversold: float = 30
    rsi_overbought: float = 70

    # Exit: reversion to mean
    exit_ema: int = 20


class MeanRevert:
    """Fade extremes when market is ranging.

    Long: price touches lower Bollinger Band + RSI oversold.
    Short: price touches upper Bollinger Band + RSI overbought.
    Exit: price crosses back to EMA (mean).
    """

    def __init__(self, params: MeanRevertParams | None = None):
        self.p = params or MeanRevertParams()

    def prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        p = self.p

        df["bb_mid"] = df["close"].rolling(p.bb_period).mean()
        bb_std = df["close"].rolling(p.bb_period).std()
        df["bb_upper"] = df["bb_mid"] + p.bb_std * bb_std
        df["bb_lower"] = df["bb_mid"] - p.bb_std * bb_std
        df["mr_rsi"] = rsi(df["close"], p.rsi_period)
        df["mr_ema"] = ema(df["close"], p.exit_ema)

        return df

    def generate_signals(
        self, df: pd.DataFrame
    ) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        p = self.p

        # Long: price at/below lower band + RSI oversold
        entry_long = (df["close"] <= df["bb_lower"]) & (df["mr_rsi"] < p.rsi_oversold)

        # Exit long: price crosses above mean EMA
        exit_long = (df["close"] > df["mr_ema"]) & (df["close"].shift(1) <= df["mr_ema"].shift(1))

        # Short: price at/above upper band + RSI overbought
        entry_short = (df["close"] >= df["bb_upper"]) & (df["mr_rsi"] > p.rsi_overbought)

        # Exit short: price crosses below mean EMA
        exit_short = (df["close"] < df["mr_ema"]) & (df["close"].shift(1) >= df["mr_ema"].shift(1))

        return entry_long, exit_long, entry_short, exit_short


def build_mr_positions(
    entry_long: np.ndarray,
    exit_long: np.ndarray,
    entry_short: np.ndarray,
    exit_short: np.ndarray,
    max_hold_bars: int = 60,
) -> np.ndarray:
    """Build position array with max holding period."""
    n = len(entry_long)
    pos = np.zeros(n, dtype=np.int8)
    state = 0
    hold_count = 0

    for i in range(n):
        if state == 1:
            hold_count += 1
            if exit_long[i] or hold_count >= max_hold_bars:
                state = 0
                hold_count = 0
            else:
                pos[i] = 1
        elif state == -1:
            hold_count += 1
            if exit_short[i] or hold_count >= max_hold_bars:
                state = 0
                hold_count = 0
            else:
                pos[i] = -1
        else:
            if entry_long[i]:
                state = 1
                pos[i] = 1
                hold_count = 0
            elif entry_short[i]:
                state = -1
                pos[i] = -1
                hold_count = 0
    return pos
