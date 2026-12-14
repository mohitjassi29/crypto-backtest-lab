"""Download Binance klines to data/raw. Existing files are reused."""
import time
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://api.binance.com/api/v3/klines"
DATA_DIR = Path(__file__).resolve().parent / "data" / "raw"
SYMBOLS = ["BTCUSDT", "ETHUSDT"]
INTERVALS = ["1h", "4h", "1d"]
START, END = "2019-01-01", "2024-01-01"
COLS = ["open", "high", "low", "close", "volume"]


def fetch_klines(symbol, interval, start_ts, end_ts, limit=1000):
    params = {"symbol": symbol, "interval": interval, "startTime": start_ts,
              "endTime": end_ts, "limit": limit}
    r = requests.get(BASE_URL, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def download_symbol(symbol, interval, start=START, end=END):
    out_path = DATA_DIR / f"{symbol}_{interval}.csv"
    if out_path.exists():  # cache is by file name: delete the file if dates change
        return pd.read_csv(out_path, parse_dates=["timestamp"], index_col="timestamp")

    current = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    end_ts = int(pd.Timestamp(end, tz="UTC").timestamp() * 1000)
    rows = []
    while current <= end_ts:
        data = fetch_klines(symbol, interval, current, end_ts)
        if not data:
            break
        rows.extend(data)
        current = data[-1][0] + 1
        time.sleep(0.1)
    if not rows:
        raise RuntimeError(f"No data returned for {symbol} {interval}")

    df = pd.DataFrame([row[:6] for row in rows], columns=["open_time"] + COLS)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df.set_index("timestamp")[COLS].astype(float).sort_index()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path)
    return df


if __name__ == "__main__":
    for symbol in SYMBOLS:
        for interval in INTERVALS:
            print(symbol, interval, len(download_symbol(symbol, interval)), "rows")
