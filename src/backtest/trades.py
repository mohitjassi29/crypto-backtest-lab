import pandas as pd

def compute_trades(position: pd.Series) -> pd.Series:
    """
    Trades are changes in position.
    """
    trades = position.diff().fillna(position)
    return trades.rename("trade")

