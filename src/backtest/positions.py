import pandas as pd

def signals_to_positions(signal: pd.Series) -> pd.Series:
    """
    Shift signal forward by 1 to avoid lookahead bias.
    """
    position = signal.shift(1).fillna(0.0)
    return position.rename("position")
