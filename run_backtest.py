"""Run every strategy on every file in data/raw and save results/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.backtest.engine import run_backtest
from src.backtest.metrics import performance_summary
from src.backtest.plots import add_drawdown_series
from src.backtest.strategies import sma_crossover, mean_reversion

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
COST = 0.0005
STRATEGIES = {
    "buy_and_hold": lambda close: pd.Series(1.0, index=close.index),
    "sma_long_short": lambda close: sma_crossover(close),
    "sma_long_flat": lambda close: sma_crossover(close).clip(lower=0.0),
    "mean_reversion": lambda close: mean_reversion(close),
}


def main():
    files = sorted((ROOT / "data" / "raw").glob("*.csv"))
    if not files:
        raise SystemExit("No CSV files in data/raw. Run: python download_data.py")
    OUT.mkdir(exist_ok=True)
    rows = []
    for path in files:
        df = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp").sort_index()
        fig, (ax_eq, ax_dd) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
        for name, strategy in STRATEGIES.items():
            bt = run_backtest(df, strategy(df["close"]), cost_per_unit=COST)
            m = performance_summary(bt)
            rows.append({"data": path.stem, "strategy": name,
                         **{k: m[k] for k in ["total_return", "cagr", "sharpe", "sortino",
                                              "max_drawdown", "turnover_abs_position_change"]}})
            ax_eq.plot(bt.index, bt["equity"], label=name, linewidth=1)
            ax_dd.plot(bt.index, add_drawdown_series(bt["equity"]), linewidth=1)
        ax_eq.set(title=path.stem, ylabel="Equity (log scale)", yscale="log")
        ax_eq.legend()
        ax_dd.set(ylabel="Drawdown")
        fig.tight_layout()
        fig.savefig(OUT / f"{path.stem}.png", dpi=130)
        plt.close(fig)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
