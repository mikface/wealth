"""OHLCV data downloader using ccxt (Binance public API, no key needed)."""

import time
from pathlib import Path

import ccxt
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def fetch_ohlcv(
    symbol: str = "BTC/USDT",
    timeframe: str = "5m",
    since: str = "2023-01-01",
    limit_per_request: int = 1000,
) -> pd.DataFrame:
    """Fetch OHLCV data from Binance and save to parquet."""
    DATA_DIR.mkdir(exist_ok=True)

    exchange = ccxt.binance(
        {"options": {"defaultType": "future"}, "enableRateLimit": True}
    )
    exchange.load_markets()

    since_ms = exchange.parse8601(f"{since}T00:00:00Z")
    now_ms = exchange.milliseconds()
    tf_ms = _timeframe_to_ms(timeframe)

    all_candles = []
    cursor = since_ms
    total = 0

    print(f"Fetching {symbol} {timeframe} from {since} ...")

    while cursor < now_ms:
        try:
            candles = exchange.fetch_ohlcv(
                symbol, timeframe, since=cursor, limit=limit_per_request
            )
        except (ccxt.RateLimitExceeded, ccxt.NetworkError) as e:
            print(f"  Rate limit / network error: {e}, retrying in 5s...")
            time.sleep(5)
            continue

        if not candles:
            break

        all_candles.extend(candles)
        total += len(candles)
        cursor = candles[-1][0] + tf_ms

        if total % 10_000 < limit_per_request:
            print(f"  {total:,} candles fetched...")

    if not all_candles:
        raise RuntimeError(f"No data fetched for {symbol} {timeframe}")

    df = pd.DataFrame(all_candles, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("timestamp").sort_index()
    df = df[~df.index.duplicated(keep="first")]

    filename = f"{symbol.replace('/', '')}_{timeframe}.parquet"
    path = DATA_DIR / filename
    df.to_parquet(path)
    print(f"Saved {len(df):,} candles to {path}")
    return df


def load_ohlcv(symbol: str = "BTC/USDT", timeframe: str = "5m") -> pd.DataFrame:
    """Load OHLCV data from parquet."""
    filename = f"{symbol.replace('/', '')}_{timeframe}.parquet"
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run download_data.py first.")
    return pd.read_parquet(path)


def _timeframe_to_ms(tf: str) -> int:
    unit = tf[-1]
    val = int(tf[:-1])
    multipliers = {"m": 60_000, "h": 3_600_000, "d": 86_400_000}
    return val * multipliers[unit]
