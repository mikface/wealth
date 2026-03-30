"""Multi-signal strategy: combine uncorrelated alpha sources.

Signal 1: ScalpV2 (existing) - trend pullback + candle patterns
Signal 2: BB Squeeze Breakout - volatility expansion after compression
Signal 3: VWAP Mean Reversion - fade deviations from session VWAP
Signal 4: Multi-TF Momentum Score - composite trend strength
Signal 5: RSI Divergence - price makes new low/high but RSI doesn't
"""

import numpy as np
import pandas as pd
from src.indicators.technical import ema, rsi


def bollinger_bands(close: pd.Series, period: int = 20, std_mult: float = 2.0):
    """Bollinger Bands with squeeze detection."""
    sma = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = sma + std_mult * std
    lower = sma - std_mult * std
    width = (upper - lower) / sma  # normalized bandwidth
    return upper, lower, sma, width


def keltner_channels(df: pd.DataFrame, ema_period: int = 20, atr_mult: float = 1.5, atr_period: int = 10):
    """Keltner Channels for squeeze detection."""
    mid = ema(df["close"], ema_period)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"] - df["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean()
    upper = mid + atr_mult * atr
    lower = mid - atr_mult * atr
    return upper, lower, mid, atr


def vwap(df: pd.DataFrame, session_bars: int = 288):
    """Rolling session VWAP (default: 288 bars = 24h for 5m)."""
    typical = (df["high"] + df["low"] + df["close"]) / 3
    vol = df["volume"]
    cum_tp_vol = (typical * vol).rolling(session_bars).sum()
    cum_vol = vol.rolling(session_bars).sum()
    return cum_tp_vol / cum_vol.replace(0, np.nan)


def build_bb_squeeze_signals(df: pd.DataFrame, bb_period: int = 20, bb_std: float = 2.0,
                              kc_period: int = 20, kc_mult: float = 1.5,
                              squeeze_lookback: int = 6):
    """BB Squeeze Breakout: enter on volatility expansion after compression.

    Squeeze = BB inside Keltner (low vol compression).
    Breakout = BB expands outside Keltner + price breaks BB.
    Direction from momentum (close vs BB midline).
    """
    bb_upper, bb_lower, bb_mid, bb_width = bollinger_bands(df["close"], bb_period, bb_std)
    kc_upper, kc_lower, kc_mid, _ = keltner_channels(df, kc_period, kc_mult)

    # Squeeze: BB is inside KC
    squeeze = (bb_lower > kc_lower) & (bb_upper < kc_upper)

    # Was in squeeze recently
    was_squeezed = squeeze.rolling(squeeze_lookback).max().fillna(0) > 0

    # No longer squeezing (expansion)
    expanding = ~squeeze & was_squeezed

    # Direction: momentum above/below midline
    mom = df["close"] - bb_mid

    entry_long = expanding & (mom > 0) & (df["close"] > bb_upper)
    entry_short = expanding & (mom < 0) & (df["close"] < bb_lower)

    # Exit: return to midline
    exit_long = df["close"] < bb_mid
    exit_short = df["close"] > bb_mid

    return entry_long, exit_long, entry_short, exit_short


def build_vwap_reversion_signals(df: pd.DataFrame, session_bars: int = 288,
                                  entry_std: float = 2.0, exit_std: float = 0.5):
    """VWAP Mean Reversion: fade extreme deviations from VWAP.

    Long when price drops > entry_std deviations below VWAP.
    Short when price rises > entry_std deviations above VWAP.
    Exit when price returns within exit_std of VWAP.
    """
    v = vwap(df, session_bars)
    # VWAP deviation in terms of rolling std
    deviation = df["close"] - v
    dev_std = deviation.rolling(session_bars).std()
    z_score = deviation / dev_std.replace(0, np.nan)

    entry_long = z_score < -entry_std
    entry_short = z_score > entry_std
    exit_long = z_score > -exit_std
    exit_short = z_score < exit_std

    return entry_long.fillna(False), exit_long.fillna(False), entry_short.fillna(False), exit_short.fillna(False)


def build_mtf_momentum_score(df_5m: pd.DataFrame, df_4h: pd.DataFrame,
                              fast_period: int = 12, slow_period: int = 26):
    """Multi-timeframe momentum score.

    Combines momentum from multiple timeframes into a single [-1, +1] score.
    - 5m: EMA cross direction + strength
    - 1h (from 5m resampled): trend direction
    - 4h: macro trend

    Score > threshold → long signal
    Score < -threshold → short signal
    """
    # 5m momentum
    ema_fast_5m = ema(df_5m["close"], fast_period)
    ema_slow_5m = ema(df_5m["close"], slow_period)
    mom_5m = (ema_fast_5m - ema_slow_5m) / ema_slow_5m

    # 1h momentum (resample 5m → 1h)
    df_1h = df_5m.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    ema_fast_1h = ema(df_1h["close"], fast_period)
    ema_slow_1h = ema(df_1h["close"], slow_period)
    mom_1h = (ema_fast_1h - ema_slow_1h) / ema_slow_1h

    # Align 1h to 5m
    mom_1h_aligned = mom_1h.reindex(df_5m.index, method="ffill")

    # 4h momentum
    ema_fast_4h = ema(df_4h["close"], fast_period)
    ema_slow_4h = ema(df_4h["close"], slow_period)
    mom_4h = (ema_fast_4h - ema_slow_4h) / ema_slow_4h

    # Align 4h to 5m with lookahead prevention
    mom_4h_shifted = mom_4h.copy()
    mom_4h_shifted.index = mom_4h_shifted.index + pd.Timedelta(hours=4)
    if df_5m.index.dtype != mom_4h_shifted.index.dtype:
        mom_4h_shifted.index = mom_4h_shifted.index.as_unit(df_5m.index.unit)
    mom_4h_aligned = pd.merge_asof(
        df_5m[["close"]], mom_4h_shifted.rename("mom_4h"),
        left_index=True, right_index=True, direction="backward",
    )["mom_4h"].fillna(0)

    # Composite score: weight higher TFs more
    # Normalize each to approximately [-1, 1] range
    def normalize_mom(m, clip_val=0.05):
        return (m / clip_val).clip(-1, 1)

    score = (
        0.2 * normalize_mom(mom_5m, 0.003) +
        0.3 * normalize_mom(mom_1h_aligned, 0.01) +
        0.5 * normalize_mom(mom_4h_aligned, 0.03)
    )

    return score.fillna(0).values


def build_rsi_divergence_signals(df: pd.DataFrame, rsi_period: int = 14,
                                  lookback: int = 50, min_divergence: float = 5.0):
    """RSI Divergence: price makes new extreme but RSI doesn't confirm.

    Bullish divergence: price makes lower low, RSI makes higher low → long
    Bearish divergence: price makes higher high, RSI makes lower high → short
    """
    r = rsi(df["close"], rsi_period)
    close = df["close"]

    entry_long = pd.Series(False, index=df.index)
    entry_short = pd.Series(False, index=df.index)

    # Rolling window divergence detection
    price_min = close.rolling(lookback).min()
    price_max = close.rolling(lookback).max()
    rsi_at_price_min = r.where(close == price_min).ffill()
    rsi_at_price_max = r.where(close == price_max).ffill()

    # Bullish: new price low but RSI is higher than at previous low
    new_low = close <= close.rolling(lookback).min()
    rsi_higher = r > r.rolling(lookback).min() + min_divergence
    entry_long = new_low & rsi_higher & (r < 40)

    # Bearish: new price high but RSI is lower than at previous high
    new_high = close >= close.rolling(lookback).max()
    rsi_lower = r < r.rolling(lookback).max() - min_divergence
    entry_short = new_high & rsi_lower & (r > 60)

    # Exit on RSI returning to neutral
    exit_long = r > 55
    exit_short = r < 45

    return entry_long.fillna(False), exit_long.fillna(False), entry_short.fillna(False), exit_short.fillna(False)
