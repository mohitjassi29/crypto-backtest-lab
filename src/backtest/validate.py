import pandas as pd

def validate_ohlcv(df: pd.DataFrame, freq: str | None = None) -> dict:
    df = df.sort_index()
    missing_cols = {"open", "high", "low", "close", "volume"} - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns: {sorted(missing_cols)}")
    report = {}

    report["n_rows"] = int(len(df))
    report["start"] = str(df.index.min())
    report["end"] = str(df.index.max())
    report["duplicates"] = int(df.index.duplicated().sum())
    report["na_counts"] = df.isna().sum().to_dict()

    if freq is not None:
        full_idx = pd.date_range(df.index.min(), df.index.max(), freq=freq)
        missing = full_idx.difference(df.index)
        report["missing_candles"] = int(len(missing))
        report["missing_first_5"] = [str(x) for x in missing[:5]]

    bad_ohlc = (
        (df["high"] < df[["open","close","low"]].max(axis=1)) |
        (df["low"] > df[["open","close","high"]].min(axis=1))
    )
    report["bad_ohlc_rows"] = int(bad_ohlc.sum())
    report["non_positive_price_rows"] = int((df[["open", "high", "low", "close"]] <= 0).any(axis=1).sum())
    report["zero_volume_rows"] = int((df["volume"] == 0).sum())
    return report
