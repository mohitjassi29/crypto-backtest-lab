# METRICS BLOCK

import numpy as np
import pandas as pd

def infer_periods_per_year(idx: pd.DatetimeIndex) -> float:
    if not isinstance(idx, pd.DatetimeIndex):
        raise TypeError("Index must be a DatetimeIndex. Use parse_dates=['timestamp'] and set_index('timestamp').")
    deltas = idx.to_series().diff().dropna()
    median_delta = deltas.median()
    sec_per_year = 365.25 * 24 * 3600
    sec_per_period = median_delta.total_seconds()
    if sec_per_period <= 0:
        raise ValueError("Non-positive median delta. Check index sorting and uniqueness.")
    return sec_per_year / sec_per_period


def max_drawdown(equity: pd.Series):
    equity = equity.dropna()
    running_max = equity.cummax()
    dd = equity / running_max - 1.0
    trough = dd.idxmin()
    mdd = float(dd.loc[trough])
    peak = equity.loc[:trough].idxmax()
    return mdd, peak, trough, dd


def drawdown_duration(equity: pd.Series):
    equity = equity.dropna()
    running_max = equity.cummax()
    underwater = equity < running_max

    start = None
    durations = []
    for t, under in underwater.items():
        if under and start is None:
            start = t
        elif (not under) and (start is not None):
            durations.append(t - start)
            start = None
    if start is not None:
        durations.append(equity.index[-1] - start)

    return max(durations) if durations else pd.Timedelta(0)


def performance_summary(bt: pd.DataFrame, rf_annual: float = 0.0) -> dict:
    if "pnl" not in bt.columns or "equity" not in bt.columns:
        raise ValueError("bt must contain 'pnl' and 'equity' columns.")

    pnl = bt["pnl"].dropna()
    equity = bt["equity"].dropna()

    if len(pnl) < 20:
        raise ValueError("Not enough data points to compute reliable metrics.")

    # Annualisation based on median bar spacing
    ppy = infer_periods_per_year(bt.index)

    # Elapsed years (safe)
    elapsed_years = (equity.index[-1] - equity.index[0]).total_seconds() / (365.25 * 24 * 3600)
    if elapsed_years <= 0:
        raise ValueError("Non-positive elapsed years. Check index ordering.")

    # Total return and CAGR
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / elapsed_years) - 1.0)

    # Annualised return/vol using log returns
    mu = float(pnl.mean())
    sig = float(pnl.std(ddof=1))

    ann_return = mu * ppy
    ann_vol = sig * np.sqrt(ppy)
    rf = np.log1p(rf_annual)
    sharpe = (ann_return - rf) / ann_vol if ann_vol > 0 else np.nan

    # Sortino
    downside_std = float(np.sqrt((np.minimum(pnl, 0.0) ** 2).mean()))
    ann_downside = downside_std * np.sqrt(ppy)
    sortino = (ann_return - rf) / ann_downside if ann_downside > 0 else np.nan

    # Drawdowns
    mdd, peak_t, trough_t, dd = max_drawdown(equity)
    calmar = cagr / abs(mdd) if (mdd < 0 and np.isfinite(cagr)) else np.nan
    dd_dur = drawdown_duration(equity)

    # Trading/cost diagnostics (optional)
    turnover = float(bt["trade"].abs().sum()) if "trade" in bt.columns else np.nan
    total_cost = float(bt["cost"].sum()) if "cost" in bt.columns else np.nan
    avg_cost = float(bt["cost"].mean()) if "cost" in bt.columns else np.nan

    # Bar-level hit stats
    active = pnl[bt["position"] != 0] if "position" in bt.columns else pnl
    win_rate = float((active > 0).mean()) if len(active) else np.nan
    avg_win = float(pnl[pnl > 0].mean()) if (pnl > 0).any() else np.nan
    avg_loss = float(pnl[pnl < 0].mean()) if (pnl < 0).any() else np.nan

    return {
        "start": str(equity.index[0]),
        "end": str(equity.index[-1]),
        "elapsed_years": float(elapsed_years),
        "periods_per_year": float(ppy),

        "total_return": total_return,
        "cagr": cagr,

        "ann_return_log": float(ann_return),
        "ann_vol": float(ann_vol),
        "sharpe": float(sharpe),
        "sortino": float(sortino),

        "max_drawdown": float(mdd),
        "calmar": float(calmar),
        "dd_peak_time": str(peak_t),
        "dd_trough_time": str(trough_t),
        "max_dd_duration": str(dd_dur),

        "win_rate_bar": win_rate,
        "avg_win_bar": avg_win,
        "avg_loss_bar": avg_loss,

        "turnover_abs_position_change": turnover,
        "total_cost": total_cost,
        "avg_cost_per_period": avg_cost,
    }
