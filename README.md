# MarketPulse AI

An educational machine learning project for stock signal research.

MarketPulse AI explores whether machine learning models can predict when a stock is likely to outperform a benchmark such as SPY over a future trading window. The project is for learning data science, time-series modeling, neural networks, and honest model evaluation. It is not financial advice.

## Project Goals

- Download historical market data for selected tickers.
- Build technical indicators and momentum features.
- Train baseline machine learning models.
- Add neural network models with TensorFlow/Keras.
- Evaluate predictions with time-aware splits and backtesting.
- Present results in a simple dashboard.

## Planned Stack

- Python
- Pandas and NumPy
- scikit-learn
- TensorFlow / Keras
- yfinance
- Matplotlib / Plotly
- Streamlit

## Layout

```text
marketpulse-ai/
  data/
    raw/              # downloaded source data
    processed/        # cleaned feature datasets
  notebooks/          # exploratory analysis
  reports/
    figures/          # generated charts
  src/
    marketpulse_ai/
      data/           # data download and loading
      features/       # feature engineering
      models/         # model training and prediction
      evaluation/     # metrics and backtesting
      app/            # dashboard entry points
  tests/              # automated tests
```

## First Milestone

The first working version will:

1. Download historical data for a ticker and SPY.
2. Generate return and technical indicator features.
3. Create a target for 5-day forward outperformance versus SPY.
4. Train a baseline classifier.
5. Report accuracy, precision, recall, and a confusion matrix.

See `NEXT_STEPS.md` for the continuation plan.

## Download Stock Data

Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Download the default starter tickers:

```bash
PYTHONPATH=src python -m marketpulse_ai.data.download
```

Download specific tickers:

```bash
PYTHONPATH=src python -m marketpulse_ai.data.download AAPL MSFT NVDA SPY --period 5y
```

Download a specific date range:

```bash
PYTHONPATH=src python -m marketpulse_ai.data.download AAPL SPY --start 2018-01-01 --end 2025-12-31
```

CSV files are saved in `data/raw`. By default, OHLC prices are auto-adjusted for splits and dividends. Add `--no-auto-adjust` if you want Yahoo's raw prices instead.

## Run A Batch Experiment

After downloading raw CSVs, run the full feature, baseline, and backtest pipeline for many tickers:

```bash
PYTHONPATH=src python -m marketpulse_ai.pipeline.run_batch AAPL MSFT NVDA TSLA --benchmark SPY --horizon 5 --transaction-cost-bps 5
```

If you omit tickers, the runner discovers downloaded raw CSV files and skips the benchmark ticker:

```bash
PYTHONPATH=src python -m marketpulse_ai.pipeline.run_batch --benchmark SPY --horizon 5 --transaction-cost-bps 5
```

Combined results are saved in `reports/batch_results_vs_SPY_5d.csv`.
The stock-focused comparison is saved in `reports/batch_stock_comparison_vs_SPY_5d.csv`.

Current engineered features include returns, volatility, moving-average ratios, volume features, RSI, and MACD.
