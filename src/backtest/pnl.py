import numpy as np
import pandas as pd

def compute_pnl(
    returns: pd.Series,
    position: pd.Series,
    cost: pd.Series
) -> pd.Series:
    """
    Strategy PnL per period.
    """
    net = np.log1p(position * np.expm1(returns) - cost)
    return net.rename("pnl")


