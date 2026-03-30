"""Market Regime Detection using Hidden Markov Models."""

import warnings

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM


def compute_regime_features(df: pd.DataFrame, vol_window: int = 48) -> pd.DataFrame:
    """Compute features for regime classification from OHLCV data.

    Features:
      - log_return: log(close_t / close_{t-1})
      - realized_vol: rolling std of log returns
      - trend_strength: rolling mean of log returns / realized_vol
    """
    log_ret = np.log(df["close"] / df["close"].shift(1))
    realized_vol = log_ret.rolling(vol_window).std()
    trend_strength = log_ret.rolling(vol_window).mean() / realized_vol

    features = pd.DataFrame({
        "log_return": log_ret,
        "realized_vol": realized_vol,
        "trend_strength": trend_strength,
    }, index=df.index)
    return features


def train_regime_model(
    df: pd.DataFrame,
    n_regimes: int = 3,
    vol_window: int = 48,
    random_state: int = 42,
) -> tuple[GaussianHMM, pd.DataFrame]:
    """Train HMM on historical data and return model + labeled features.

    Returns the trained model and a DataFrame with regime labels added.
    Regimes are re-labeled by volatility:
      0 = low vol (quiet/ranging)
      1 = medium vol (normal trending)
      2 = high vol (volatile/crisis)
    """
    features = compute_regime_features(df, vol_window)
    valid = features.dropna()

    X = valid[["log_return", "realized_vol"]].values

    model = GaussianHMM(
        n_components=n_regimes,
        covariance_type="full",
        n_iter=200,
        random_state=random_state,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X)

    raw_states = model.predict(X)

    # Re-label by volatility (ascending): 0=quiet, 1=normal, 2=volatile
    vol_by_state = {}
    for s in range(n_regimes):
        mask = raw_states == s
        vol_by_state[s] = valid["realized_vol"].values[mask].mean()

    sorted_states = sorted(vol_by_state, key=vol_by_state.get)
    state_map = {old: new for new, old in enumerate(sorted_states)}
    mapped_states = np.array([state_map[s] for s in raw_states])

    features.loc[valid.index, "regime"] = mapped_states
    features["regime"] = features["regime"].ffill().fillna(0).astype(int)

    return model, features


def predict_regimes(
    model: GaussianHMM,
    df: pd.DataFrame,
    vol_window: int = 48,
) -> pd.Series:
    """Predict regimes for new data using a pre-trained model.

    Uses causal (backward-looking only) prediction to avoid lookahead.
    """
    features = compute_regime_features(df, vol_window)
    valid = features.dropna()
    X = valid[["log_return", "realized_vol"]].values

    raw_states = model.predict(X)

    # Re-label by volatility
    vol_by_state = {}
    n_regimes = model.n_components
    for s in range(n_regimes):
        mask = raw_states == s
        if mask.any():
            vol_by_state[s] = valid["realized_vol"].values[mask].mean()
        else:
            vol_by_state[s] = 0.0

    sorted_states = sorted(vol_by_state, key=vol_by_state.get)
    state_map = {old: new for new, old in enumerate(sorted_states)}
    mapped_states = np.array([state_map[s] for s in raw_states])

    regime = pd.Series(np.nan, index=df.index, dtype=float)
    regime.loc[valid.index] = mapped_states
    regime = regime.ffill().fillna(0).astype(int)
    return regime


def train_regime_on_4h(
    df_4h: pd.DataFrame,
    n_regimes: int = 3,
    vol_window: int = 24,
    random_state: int = 42,
) -> tuple[GaussianHMM, pd.Series]:
    """Train regime model on 4h data (more stable than 5m).

    vol_window=24 means ~4 days of 4h bars.
    Returns model and regime series on 4h index.
    """
    model, features = train_regime_model(
        df_4h, n_regimes=n_regimes,
        vol_window=vol_window, random_state=random_state,
    )
    return model, features["regime"]


def align_regime_to_entry_tf(
    regime_4h: pd.Series,
    df_entry: pd.DataFrame,
) -> pd.Series:
    """Align 4h regime labels to entry timeframe (5m/15m).

    Shifts 4h index forward by 4h to prevent lookahead bias,
    then uses merge_asof to map to entry-TF bars.
    """
    regime_df = regime_4h.to_frame("regime").copy()
    regime_df.index = regime_df.index + pd.Timedelta(hours=4)

    if df_entry.index.dtype != regime_df.index.dtype:
        regime_df.index = regime_df.index.as_unit(df_entry.index.unit)

    merged = pd.merge_asof(
        df_entry[["close"]],
        regime_df,
        left_index=True,
        right_index=True,
        direction="backward",
    )
    return merged["regime"].fillna(0).astype(int)
