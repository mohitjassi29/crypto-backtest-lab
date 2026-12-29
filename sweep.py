import itertools
import pandas as pd
from src.backtest.engine import run_backtest
from src.backtest.metrics import performance_summary
from src.backtest.strategies import mean_reversion
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COST = 0.0005

df = pd.read_csv(
    "data/raw/BTCUSDT_1d.csv", parse_dates=["timestamp"], index_col="timestamp"
).sort_index()
train = df.loc["2019":"2021"]

rows = []
for n, entry in itertools.product([10, 20, 50, 100], [1.0, 1.5, 2.0, 2.5]):
    signal = mean_reversion(train["close"], n, entry)
    bt = run_backtest(train, signal, cost_per_unit=COST)
    m = performance_summary(bt)
    rows.append({"n": n, "entry": entry, "sharpe": m["sharpe"]})

print(pd.DataFrame(rows).pivot(index="n", columns="entry", values="sharpe").round(2))

test = df.loc["2022":"2023"]
sig = mean_reversion(test["close"], 10, 2.5)
print("OOS Sharpe (n=10, entry=2.5):", performance_summary(run_backtest(test, sig, cost_per_unit=COST))["sharpe"])

bt = run_backtest(test, sig, cost_per_unit=COST)
print("Position changes:", (bt["position"].diff().abs() > 0).sum())   # number of position changes
bh = pd.Series(1.0, index=test.index)
print("Buy-and-hold Sharpe 2022-23:", performance_summary(run_backtest(test, bh, cost_per_unit=COST))["sharpe"])

grid = pd.DataFrame(rows).pivot(index="n", columns="entry", values="sharpe")
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(grid.values, cmap="RdYlGn", vmin=-2, vmax=2)
ax.set_xticks(range(len(grid.columns)), grid.columns)
ax.set_yticks(range(len(grid.index)), grid.index)
ax.set(xlabel="entry (z threshold)", ylabel="n (window)", title="BTC 1d mean reversion, Sharpe 2019-2021")
for i in range(grid.shape[0]):
    for j in range(grid.shape[1]):
        ax.text(j, i, f"{grid.values[i, j]:.2f}", ha="center", va="center")
fig.colorbar(im)
fig.tight_layout()
fig.savefig("results/sweep_btc_1d.png", dpi=130)