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

def mean_reversion(close, n=20, entry=2.0):
    z = zscore(close, n).to_numpy()
    pos = np.zeros(len(z))
    for i in range(1, len(z)):
        prev = pos[i - 1]
        if np.isnan(z[i]):
            pos[i] = 0.0
        elif prev == 0:
            pos[i] = 1.0 if z[i] < -entry else (-1.0 if z[i] > entry else 0.0)
        elif prev == 1 and z[i] >= 0:
            pos[i] = 0.0
        elif prev == -1 and z[i] <= 0:
            pos[i] = 0.0
        else:
            pos[i] = prev
    return pd.Series(pos, index=close.index, name="signal")
