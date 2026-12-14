# Crypto Backtest Lab

A small vectorised backtester for BTCUSDT and ETHUSDT spot candles from Binance
(1h, 4h, 1d; 2019-01-01 to 2024-01-01).

## Run

    pip install -r requirements.txt
    python download_data.py    # skips files already in data/raw
    python run_backtest.py     # writes results/summary.csv and one figure per file
    python -m pytest

## Method

- The signal is formed at the close of bar t and held over bar t+1 (assumes a fill at that close).
- Per-bar log PnL: ln(1 + position * (exp(r) - 1) - cost), rebalanced every bar.
- Cost: 5 bps per unit of position change.
- Strategies: buy and hold, SMA(20/100) long/short, SMA(20/100) long/flat.

## Results (Sharpe, zero risk-free rate)

| Data | Buy and hold | SMA long/short | SMA long/flat |
|---|---|---|---|
| BTC 1d | 0.71 | 0.27 | 0.74 |
| BTC 4h | 0.74 | 0.46 | 1.11 |
| BTC 1h | 0.72 | 0.01 | 0.81 |
| ETH 1d | 0.64 | 0.01 | 0.52 |
| ETH 4h | 0.68 | 0.70 | 1.23 |
| ETH 1h | 0.67 | 0.14 | 0.91 |

Long/short trails buy and hold on five of six files. Long/flat beats it on five of six,
but results vary widely with bar size (the windows are counted in bars).

## Limitations

- One parameter pair, evaluated on the full sample: no out-of-sample test yet.
- No funding or borrow cost for shorts, and no slippage beyond the flat cost.
- Missing candles in the 1h and 4h data are left as gaps.

## Next

Mean reversion strategy, parameter sweep, walk-forward evaluation.
