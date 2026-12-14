import numpy as np
import pandas as pd
from src.backtest.engine import run_backtest

def make_df():
    idx = pd.date_range("2020-01-01", periods=4, freq="1D", tz="UTC")
    return pd.DataFrame({"close": [100.0, 110.0, 99.0, 120.0]}, index=idx)

def test_buy_and_hold_matches_price_return():
    df = make_df()
    bt = run_backtest(df, pd.Series(1.0, index=df.index), cost_per_unit=0.0)
    assert np.isclose(bt["equity"].iloc[-1], 1.2)

def test_short_uses_simple_returns():
    df = make_df()
    bt = run_backtest(df, pd.Series(-1.0, index=df.index), cost_per_unit=0.0)
    assert np.isclose(bt["equity"].iloc[-1], 0.9 * 1.1 * (1 - 21 / 99))
