# PLOTS
import pandas as pd

def add_drawdown_series(equity: pd.Series) -> pd.Series:
    running_max = equity.cummax()
    dd = equity / running_max - 1.0
    return dd.rename("drawdown")

def rolling_sharpe(pnl: pd.Series, periods_per_year: float, window: int) -> pd.Series:
    mu = pnl.rolling(window).mean() * periods_per_year
    sig = pnl.rolling(window).std(ddof=1) * (periods_per_year ** 0.5)
    rs = mu / sig.where(sig > 1e-12)  # NaN while flat
    return rs.rename("rolling_sharpe")
