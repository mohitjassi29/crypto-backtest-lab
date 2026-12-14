import pandas as pd
import numpy as np

def compute_log_returns(df: pd.DataFrame) -> pd.Series:
    """
    Compute log returns from close prices.
    """
    close = df["close"]
    log_ret = np.log(close).diff().fillna(0.0)
    return log_ret.rename("log_return")

