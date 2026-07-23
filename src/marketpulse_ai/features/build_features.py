"""Build model-ready features from raw stock CSV files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
REQUIRED_COLUMNS = ["Date", "Close", "High", "Low", "Open", "Volume"]
FEATURE_COLUMNS = [
    "daily_return",
    "return_5d",
    "return_10d",
    "return_20d",
    "volatility_20d",
    "ma_20_ratio",
    "ma_50_ratio",
    "volume_change_5d",
    "volume_zscore_20d",
    "high_low_range",
    "open_close_return",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
]


def normalize_ticker(ticker: str) -> str:
    """Normalize ticker symbols for filenames and matching."""
    return ticker.strip().upper()


def find_latest_ticker_file(input_dir: Path, ticker: str) -> Path:
    """Find the most recently modified raw CSV for a ticker."""
    ticker = normalize_ticker(ticker)
    matches = sorted(input_dir.glob(f"{ticker}_*.csv"), key=lambda path: path.stat().st_mtime)
    if not matches:
        raise FileNotFoundError(f"No raw CSV found for {ticker} in {input_dir}.")
    return matches[-1]


def load_price_data(path: Path) -> pd.DataFrame:
    """Load and validate one raw OHLCV CSV."""
    data = pd.read_csv(path, parse_dates=["Date"])
    missing_columns = set(REQUIRED_COLUMNS) - set(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"{path} is missing required column(s): {missing}")

    data = data[REQUIRED_COLUMNS].copy()
    data = data.sort_values("Date").drop_duplicates(subset="Date", keep="last")
    for column in ["Close", "High", "Low", "Open", "Volume"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    return data.dropna(subset=["Date", "Close", "High", "Low", "Open", "Volume"])


def calculate_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Calculate Relative Strength Index using Wilder-style smoothing."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    average_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    average_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    relative_strength = average_gain / average_loss
    rsi = 100 - (100 / (1 + relative_strength))
    return rsi.where(average_loss != 0, 100)


def add_macd_features(
    features: pd.DataFrame,
    fast_span: int = 12,
    slow_span: int = 26,
    signal_span: int = 9,
) -> pd.DataFrame:
    """Add MACD, signal, and histogram columns."""
    fast_ema = features["Close"].ewm(span=fast_span, adjust=False).mean()
    slow_ema = features["Close"].ewm(span=slow_span, adjust=False).mean()

    features["macd"] = fast_ema - slow_ema
    features["macd_signal"] = features["macd"].ewm(span=signal_span, adjust=False).mean()
    features["macd_hist"] = features["macd"] - features["macd_signal"]
    return features


def add_technical_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create transparent, beginner-friendly technical features."""
    features = data.copy()

    features["daily_return"] = features["Close"].pct_change()
    features["return_5d"] = features["Close"].pct_change(5)
    features["return_10d"] = features["Close"].pct_change(10)
    features["return_20d"] = features["Close"].pct_change(20)
    features["volatility_20d"] = features["daily_return"].rolling(20).std()
    features["ma_20_ratio"] = features["Close"] / features["Close"].rolling(20).mean() - 1
    features["ma_50_ratio"] = features["Close"] / features["Close"].rolling(50).mean() - 1
    features["volume_change_5d"] = features["Volume"].pct_change(5)

    rolling_volume_mean = features["Volume"].rolling(20).mean()
    rolling_volume_std = features["Volume"].rolling(20).std()
    features["volume_zscore_20d"] = (features["Volume"] - rolling_volume_mean) / rolling_volume_std

    features["high_low_range"] = (features["High"] - features["Low"]) / features["Close"]
    features["open_close_return"] = features["Close"] / features["Open"] - 1
    features["rsi_14"] = calculate_rsi(features["Close"], window=14)
    features = add_macd_features(features)
    return features


def add_outperformance_target(
    stock_features: pd.DataFrame,
    benchmark_data: pd.DataFrame,
    horizon: int,
) -> pd.DataFrame:
    """Add a binary target for forward outperformance versus the benchmark."""
    benchmark = benchmark_data[["Date", "Close"]].rename(columns={"Close": "benchmark_close"})
    dataset = stock_features.merge(benchmark, on="Date", how="inner")

    stock_forward_return = dataset["Close"].shift(-horizon) / dataset["Close"] - 1
    benchmark_forward_return = (
        dataset["benchmark_close"].shift(-horizon) / dataset["benchmark_close"] - 1
    )

    dataset[f"forward_return_{horizon}d"] = stock_forward_return
    dataset[f"benchmark_forward_return_{horizon}d"] = benchmark_forward_return
    dataset[f"target_outperform_{horizon}d"] = (
        stock_forward_return > benchmark_forward_return
    ).astype("Int64")
    return dataset


def clean_dataset(dataset: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Drop rows that cannot be used for training yet."""
    target_column = f"target_outperform_{horizon}d"
    forward_columns = [f"forward_return_{horizon}d", f"benchmark_forward_return_{horizon}d"]

    dataset = dataset.replace([np.inf, -np.inf], np.nan)
    dataset = dataset.dropna(subset=FEATURE_COLUMNS + forward_columns + [target_column])
    dataset[target_column] = dataset[target_column].astype(int)

    keep_columns = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "benchmark_close",
        *FEATURE_COLUMNS,
        *forward_columns,
        target_column,
    ]
    return dataset[keep_columns].reset_index(drop=True)


def build_feature_dataset(
    ticker: str,
    benchmark: str = "SPY",
    input_dir: Path = DEFAULT_INPUT_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    horizon: int = 5,
) -> Path:
    """Build and save a processed feature dataset for one stock ticker."""
    ticker = normalize_ticker(ticker)
    benchmark = normalize_ticker(benchmark)

    stock_path = find_latest_ticker_file(input_dir, ticker)
    benchmark_path = find_latest_ticker_file(input_dir, benchmark)

    stock_data = load_price_data(stock_path)
    benchmark_data = load_price_data(benchmark_path)

    stock_features = add_technical_features(stock_data)
    dataset = add_outperformance_target(stock_features, benchmark_data, horizon=horizon)
    dataset = clean_dataset(dataset, horizon=horizon)

    if dataset.empty:
        raise ValueError(
            f"No usable rows left for {ticker}. Try downloading a longer date range."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{ticker}_features_vs_{benchmark}_{horizon}d.csv"
    dataset.to_csv(output_path, index=False)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build ML features and an outperformance target from raw stock CSVs."
    )
    parser.add_argument("ticker", help="Stock ticker to build features for, such as AAPL.")
    parser.add_argument(
        "--benchmark",
        default="SPY",
        help="Benchmark ticker used for the outperformance target. Default: SPY.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=5,
        help="Forward trading-day horizon for the target. Default: 5.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing raw ticker CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where processed feature CSVs will be written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = build_feature_dataset(
        ticker=args.ticker,
        benchmark=args.benchmark,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        horizon=args.horizon,
    )
    print(f"Saved processed features -> {output_path}")


if __name__ == "__main__":
    main()
