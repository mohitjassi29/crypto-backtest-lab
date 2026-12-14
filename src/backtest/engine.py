import pandas as pd
from src.backtest.returns import compute_log_returns
from src.backtest.positions import signals_to_positions
from src.backtest.trades import compute_trades
from src.backtest.costs import linear_cost
from src.backtest.pnl import compute_pnl
from src.backtest.equity import equity_curve

def run_backtest(
    df: pd.DataFrame,
    signal: pd.Series,
    cost_per_unit: float = 0.0005
) -> pd.DataFrame:
    """
    Full backtest pipeline.
    """
    signal = signal.reindex(df.index).fillna(0.0).rename("signal")
    returns = compute_log_returns(df)
    position = signals_to_positions(signal)
    trades = compute_trades(position)
    costs = linear_cost(trades, cost_per_unit)
    pnl = compute_pnl(returns, position, costs)
    equity = equity_curve(pnl)

    out = pd.concat(
        [returns, signal, position, trades, costs, pnl, equity],
        axis=1
    )
    return out

