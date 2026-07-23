"""Train baseline classifiers for stock outperformance prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from marketpulse_ai.features.build_features import FEATURE_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"


def normalize_ticker(ticker: str) -> str:
    """Normalize ticker symbols for filenames and matching."""
    return ticker.strip().upper()


def find_feature_file(
    processed_dir: Path,
    ticker: str,
    benchmark: str,
    horizon: int,
) -> Path:
    """Find the processed feature CSV for this experiment."""
    ticker = normalize_ticker(ticker)
    benchmark = normalize_ticker(benchmark)
    path = processed_dir / f"{ticker}_features_vs_{benchmark}_{horizon}d.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Feature file not found: {path}. Run build_features.py first."
        )
    return path


def load_feature_dataset(path: Path, horizon: int) -> tuple[pd.DataFrame, str]:
    """Load processed features and validate the expected columns."""
    data = pd.read_csv(path, parse_dates=["Date"])
    target_column = f"target_outperform_{horizon}d"
    required_columns = {"Date", target_column, *FEATURE_COLUMNS}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"{path} is missing required column(s): {missing}")

    data = data.sort_values("Date").reset_index(drop=True)
    return data, target_column


def split_by_time(
    data: pd.DataFrame,
    target_column: str,
    test_size: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split rows chronologically to avoid training on future data."""
    if not 0 < test_size < 1:
        raise ValueError("--test-size must be between 0 and 1.")

    split_index = int(len(data) * (1 - test_size))
    if split_index <= 0 or split_index >= len(data):
        raise ValueError("Not enough rows for the requested train/test split.")

    x = data[FEATURE_COLUMNS]
    y = data[target_column]
    return x.iloc[:split_index], x.iloc[split_index:], y.iloc[:split_index], y.iloc[split_index:]


def build_models() -> dict[str, Any]:
    """Create baseline models for comparison."""
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
        ),
    }


def score_model(model: Any, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    """Evaluate a fitted classifier on the test set."""
    predictions = model.predict(x_test)
    scores: dict[str, Any] = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }

    if hasattr(model, "predict_proba") and len(set(y_test)) > 1:
        probabilities = model.predict_proba(x_test)[:, 1]
        scores["roc_auc"] = roc_auc_score(y_test, probabilities)

    return scores


def train_baselines(
    ticker: str,
    benchmark: str = "SPY",
    horizon: int = 5,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    test_size: float = 0.2,
) -> Path:
    """Train baseline models and save a metrics report."""
    ticker = normalize_ticker(ticker)
    benchmark = normalize_ticker(benchmark)
    feature_path = find_feature_file(processed_dir, ticker, benchmark, horizon)
    data, target_column = load_feature_dataset(feature_path, horizon)
    x_train, x_test, y_train, y_test = split_by_time(data, target_column, test_size)

    report: dict[str, Any] = {
        "ticker": ticker,
        "benchmark": benchmark,
        "horizon": horizon,
        "feature_file": str(feature_path),
        "rows": int(len(data)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "train_start": str(data["Date"].iloc[0].date()),
        "train_end": str(data["Date"].iloc[len(x_train) - 1].date()),
        "test_start": str(data["Date"].iloc[len(x_train)].date()),
        "test_end": str(data["Date"].iloc[-1].date()),
        "target_balance": {
            str(label): int(count)
            for label, count in data[target_column].value_counts().sort_index().items()
        },
        "models": {},
    }

    for model_name, model in build_models().items():
        model.fit(x_train, y_train)
        report["models"][model_name] = score_model(model, x_test, y_test)

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"{ticker}_baseline_vs_{benchmark}_{horizon}d.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train baseline models on processed stock features."
    )
    parser.add_argument("ticker", help="Stock ticker to train on, such as AAPL.")
    parser.add_argument(
        "--benchmark",
        default="SPY",
        help="Benchmark ticker used in the processed target. Default: SPY.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=5,
        help="Forward trading-day horizon for the target. Default: 5.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help="Directory containing processed feature CSVs.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Directory where metrics reports will be written.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of latest rows reserved for testing. Default: 0.2.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report_path = train_baselines(
        ticker=args.ticker,
        benchmark=args.benchmark,
        horizon=args.horizon,
        processed_dir=args.processed_dir,
        reports_dir=args.reports_dir,
        test_size=args.test_size,
    )
    print(f"Saved baseline metrics -> {report_path}")


if __name__ == "__main__":
    main()
