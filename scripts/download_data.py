#!/usr/bin/env python3
"""Download BTCUSDT OHLCV data for backtesting."""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from src.data.downloader import fetch_ohlcv

if __name__ == "__main__":
    fetch_ohlcv("BTC/USDT", "5m", since="2023-01-01")
    fetch_ohlcv("BTC/USDT", "4h", since="2023-01-01")
    print("\nDone! Data saved to data/ directory.")
