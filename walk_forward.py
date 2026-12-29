import itertools
import pandas as pd
from src.backtest.engine import run_backtest
from src.backtest.metrics import performance_summary
from src.backtest.strategies import mean_reversion

COST = 0.0005
TRAIN, TEST = 730, 180
GRID = list(itertools.product([10, 20, 50, 100], [1.0, 1.5, 2.0, 2.5]))

df = pd.read_csv(
    "data/raw/BTCUSDT_1d.csv", parse_dates=["timestamp"], index_col="timestamp"
).sort_index()

pieces = []   # one chunk of out-of-sample signal per fold
start = 0
while start + TRAIN + TEST <= len(df):
    train = df.iloc[start : start + TRAIN]
    test_end = start + TRAIN + TEST

    # 1. find the best (n, entry) on train, by Sharpe
    rows = []
    for n, entry in GRID:
    	s = mean_reversion(train["close"], n, entry)
    	bt_train = run_backtest(train, s, cost_per_unit=COST)
    	m = performance_summary(bt_train)
    	rows.append({"n": n, "entry": entry, "sharpe": m["sharpe"]})

    top = max(rows, key=lambda r: r["sharpe"])
    best = (top["n"], top["entry"])

    # 2. build the signal on train + test together (so the rolling window is warm),
    #    then keep only the test part
    sig = mean_reversion(df["close"].iloc[start:test_end], best[0], best[1])
    pieces.append(sig.iloc[TRAIN:])

    print(df.index[start + TRAIN].date(), "best", best)
    start += TEST

# 3. stitch the test pieces and backtest them once, so costs are charged when parameters switch
signal = pd.concat(pieces)
oos = df.loc[signal.index]
bt = run_backtest(oos, signal, cost_per_unit=COST)
print("Walk-forward Sharpe:", performance_summary(bt)["sharpe"])
print("Position changes:", (bt["position"].diff().abs() > 0).sum())
bh = pd.Series(1.0, index=oos.index)
print("Buy-and-hold Sharpe, same dates:", performance_summary(run_backtest(oos, bh, cost_per_unit=COST))["sharpe"])