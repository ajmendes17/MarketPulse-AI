# MarketPulse AI

An educational machine learning project for stock signal research.

MarketPulse AI explores whether machine learning models can predict when a stock is likely to outperform a benchmark such as SPY over a future trading window. The project is for learning data science, time-series modeling, neural networks, and honest model evaluation. 

IT IS NOT FINANCIAL ADVICE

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

