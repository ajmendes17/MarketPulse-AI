# Next Steps

MarketPulse AI now has a working stock-data pipeline, engineered features, baseline classifiers, a simple dense neural network, backtests, batch reports, and a Streamlit dashboard.

The current focus is improving how honestly we evaluate model signals.

## Current State

Already working:

- Download stock and benchmark data with `yfinance`.
- Build feature datasets with returns, volatility, moving-average ratios, volume features, RSI, and MACD.
- Train logistic regression and random forest baselines.
- Train a dense neural network using the sklearn MLP backend.
- Backtest baseline model signals against stock buy-and-hold and SPY buy-and-hold.
- Backtest neural-net signals with confidence thresholds.
- Run batch baseline and neural-net experiments across downloaded tickers.
- Run neural-net confidence threshold sweeps.
- Save sklearn neural-net training history.
- View strategy, classifier, neural-net backtest, threshold sweep, and training-history results in the Streamlit dashboard.

## 1. Neural-Net Backtesting

Status: implemented for single tickers and batch runs.

Goal: keep using neural-net backtests to compare classifier quality against actual strategy performance.

Command:

```bash
PYTHONPATH=src python -m marketpulse_ai.evaluation.backtest_neural_net AAPL --benchmark SPY --horizon 5 --transaction-cost-bps 5
```

Useful variants:

```bash
PYTHONPATH=src python -m marketpulse_ai.evaluation.backtest_neural_net AAPL --benchmark SPY --horizon 5 --confidence-threshold 0.60 --transaction-cost-bps 5
```

Done when:

- A neural-net backtest JSON report is saved in `reports/`.
- A neural-net trade log CSV is saved in `reports/`.
- A neural-net equity/drawdown chart is saved in `reports/figures/`.
- The dashboard shows neural-net strategy results beside classifier metrics.

## 2. Confidence Threshold Experiments

Goal: learn whether stricter model confidence improves strategy quality.

Try thresholds such as:

```text
0.50
0.55
0.60
0.65
0.70
```

Mental model:

```text
Only hold the stock if probability_outperform >= confidence_threshold.
Otherwise hold SPY or cash.
```

What to watch:

- Total return
- Precision
- Number of stock allocations
- Drawdown
- Whether the strategy beats the stock itself, not only SPY

## 3. Threshold Sweeps

Status: implemented.

Goal: run several confidence thresholds in one command and rank the outcomes.

Command:

```bash
PYTHONPATH=src python -m marketpulse_ai.evaluation.sweep_neural_thresholds AAPL --benchmark SPY --thresholds 0.50 0.55 0.60 0.65 0.70
```

Done when:

- Each threshold writes a backtest report.
- A compact threshold comparison CSV is saved.
- The dashboard can show which threshold worked best per ticker.

## 4. Save Training History

Status: implemented for the sklearn neural-net backend.

Goal: make neural-network learning visible.

Add:

- Loss per epoch
- Validation loss per epoch
- Accuracy per epoch
- Validation accuracy per epoch

Training-history CSVs are saved beside neural-net reports and can be inspected in the dashboard threshold sweep section.

## 5. Longer Neural-Net Experiments

Goal: test whether the neural network improves with more training or a different shape.

Try:

```bash
PYTHONPATH=src python -m marketpulse_ai.models.train_neural_net AAPL --benchmark SPY --horizon 5 --epochs 100 --batch-size 256
PYTHONPATH=src python -m marketpulse_ai.models.train_neural_net AAPL --benchmark SPY --horizon 5 --epochs 200 --batch-size 256
```

Possible architectures later:

```text
15 -> 32 -> 16 -> 1
15 -> 64 -> 32 -> 1
15 -> 32 -> 16 -> 8 -> 1
```

## 6. Walk-Forward Validation

Goal: evaluate the model more like a real trading research workflow.

Instead of one train/test split:

```text
train on period 1 -> test on period 2
train on periods 1-2 -> test on period 3
train on periods 1-3 -> test on period 4
```

This helps reveal whether the model is robust or only lucky on one test window.

## Recommended Next Action

Run longer neural-net experiments and compare whether additional epochs improve threshold-sweep results, then move toward walk-forward validation.
