import pandas as pd
import numpy as np

def equity_curve(pnl: pd.Series, initial_capital: float = 1.0) -> pd.Series:
    """
    Convert PnL series to equity curve.
    """
    equity = initial_capital * np.exp(pnl.cumsum())
    return equity.rename("equity")
