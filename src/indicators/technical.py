"""Technical indicators - pure pandas/numpy, no external TA libraries."""

import numpy as np
import pandas as pd


# ── Moving Averages ──────────────────────────────────────────────────────

def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


# ── RSI ──────────────────────────────────────────────────────────────────

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    result = 100 - (100 / (1 + rs))
    # avg_loss==0 means all gains → RSI=100; both zero → RSI=50
    fill = pd.Series(np.where(avg_gain > 0, 100.0, 50.0), index=result.index)
    return result.fillna(fill)


# ── ADX ──────────────────────────────────────────────────────────────────

def adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Compute ADX, +DI, -DI using Wilder's smoothing."""
    high, low, close = df["high"], df["low"], df["close"]
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    plus_dm = (high - prev_high).clip(lower=0)
    minus_dm = (prev_low - low).clip(lower=0)
    plus_dm = plus_dm.where(plus_dm > minus_dm, 0)
    minus_dm = minus_dm.where(minus_dm > plus_dm, 0)

    alpha = 1 / period
    atr = tr.ewm(alpha=alpha, min_periods=period, adjust=False).mean()
    smooth_plus = plus_dm.ewm(alpha=alpha, min_periods=period, adjust=False).mean()
    smooth_minus = minus_dm.ewm(alpha=alpha, min_periods=period, adjust=False).mean()

    plus_di = 100 * smooth_plus / atr
    minus_di = 100 * smooth_minus / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    adx_val = dx.ewm(alpha=alpha, min_periods=period, adjust=False).mean()

    return pd.DataFrame({
        "adx": adx_val,
        "plus_di": plus_di,
        "minus_di": minus_di,
    }, index=df.index)


# ── Candlestick Patterns (vectorized) ───────────────────────────────────

def bullish_engulfing(df: pd.DataFrame) -> pd.Series:
    o, c = df["open"], df["close"]
    prev_o, prev_c = o.shift(1), c.shift(1)
    return (prev_c < prev_o) & (c > o) & (o <= prev_c) & (c >= prev_o)


def bearish_engulfing(df: pd.DataFrame) -> pd.Series:
    o, c = df["open"], df["close"]
    prev_o, prev_c = o.shift(1), c.shift(1)
    return (prev_c > prev_o) & (c < o) & (o >= prev_c) & (c <= prev_o)


def bullish_pin_bar(df: pd.DataFrame) -> pd.Series:
    o, h, c, l = df["open"], df["high"], df["close"], df["low"]
    body = (c - o).abs()
    lower_wick = pd.concat([o, c], axis=1).min(axis=1) - l
    upper_wick = h - pd.concat([o, c], axis=1).max(axis=1)
    return (lower_wick >= 2 * body) & (upper_wick <= body * 0.5) & (body > 0)


def bearish_pin_bar(df: pd.DataFrame) -> pd.Series:
    """Shooting star: long upper wick, small lower wick."""
    o, h, c, l = df["open"], df["high"], df["close"], df["low"]
    body = (c - o).abs()
    lower_wick = pd.concat([o, c], axis=1).min(axis=1) - l
    upper_wick = h - pd.concat([o, c], axis=1).max(axis=1)
    return (upper_wick >= 2 * body) & (lower_wick <= body * 0.5) & (body > 0)


def inside_bar_breakout(df: pd.DataFrame) -> pd.Series:
    """Inside bar breakout UP: prev bar inside, current closes above its high."""
    h, l, c = df["high"], df["low"], df["close"]
    prev_is_inside = (h.shift(1) < h.shift(2)) & (l.shift(1) > l.shift(2))
    return prev_is_inside & (c > h.shift(1))


def inside_bar_breakdown(df: pd.DataFrame) -> pd.Series:
    """Inside bar breakout DOWN: prev bar inside, current closes below its low."""
    h, l, c = df["high"], df["low"], df["close"]
    prev_is_inside = (h.shift(1) < h.shift(2)) & (l.shift(1) > l.shift(2))
    return prev_is_inside & (c < l.shift(1))
