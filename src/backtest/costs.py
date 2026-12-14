import pandas as pd

def linear_cost(trades: pd.Series, cost_per_unit: float) -> pd.Series:
    """
    Linear transaction cost model.
    cost_per_unit is in return units (e.g. 0.0005 = 5 bps)
    """
    costs = trades.abs() * cost_per_unit
    return costs.rename("cost")

