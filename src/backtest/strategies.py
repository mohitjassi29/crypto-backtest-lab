import numpy as np
import pandas as pd

def sma_crossover(close: pd.Series, fast: int = 20, slow: int = 100) -> pd.Series:
    """Signal known at the close of bar t. The engine applies the one-bar lag."""
    ma_fast = close.rolling(fast).mean()
    ma_slow = close.rolling(slow).mean()
    sig = np.where(ma_fast > ma_slow, 1.0, -1.0)
    sig = np.where(ma_slow.isna(), 0.0, sig)
    return pd.Series(sig, index=close.index, name="signal")

def zscore(close: pd.Series, n: int = 20) -> pd.Series:
    roll = close.rolling(n)
    mu = roll.mean()
    sigma = roll.std()
    return (close - mu) / sigma.where(sigma > 1e-12)
