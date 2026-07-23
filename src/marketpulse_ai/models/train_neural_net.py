"""Train a simple dense neural network for stock outperformance prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from marketpulse_ai.features.build_features import FEATURE_COLUMNS
from marketpulse_ai.models.train_baseline import (
    DEFAULT_PROCESSED_DIR,
    DEFAULT_REPORTS_DIR,
    find_feature_file,
    load_feature_dataset,
    normalize_ticker,
    split_by_time,
)


def split_training_validation(
    x_train: np.ndarray,
    y_train: pd.Series,
    validation_size: float,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray | None]:
    """Reserve the latest training rows for validation."""
    if not 0 <= validation_size < 1:
        raise ValueError("--validation-size must be between 0 and 1.")

    y_values = y_train.to_numpy()
    if validation_size == 0:
        return x_train, None, y_values, None

    validation_rows = int(len(x_train) * validation_size)
    if validation_rows <= 0 or validation_rows >= len(x_train):
        raise ValueError("Not enough training rows for the requested validation split.")

    return (
        x_train[:-validation_rows],
        x_train[-validation_rows:],
        y_values[:-validation_rows],
        y_values[-validation_rows:],
    )


def build_sklearn_mlp(
    epochs: int,
    batch_size: int,
    learning_rate: float,
    random_seed: int,
    verbose: int,
) -> MLPClassifier:
    """Create a small scikit-learn multilayer perceptron."""
    return MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        batch_size=batch_size,
        learning_rate_init=learning_rate,
        max_iter=epochs,
        shuffle=False,
        random_state=random_seed,
        verbose=bool(verbose),
    )


def train_sklearn_mlp_with_history(
    model: MLPClassifier,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_validation: np.ndarray | None,
    y_validation: np.ndarray | None,
    epochs: int,
    verbose: int,
) -> list[dict[str, float | int | None]]:
    """Train an sklearn MLP one epoch at a time and collect learning history."""
    history: list[dict[str, float | int | None]] = []
    classes = np.array([0, 1])

    for epoch in range(1, epochs + 1):
        model.partial_fit(x_fit, y_fit, classes=classes)
        train_probabilities = model.predict_proba(x_fit)
        train_predictions = model.predict(x_fit)
        row: dict[str, float | int | None] = {
            "epoch": epoch,
            "loss": float(model.loss_),
            "accuracy": float(accuracy_score(y_fit, train_predictions)),
            "validation_loss": None,
            "validation_accuracy": None,
        }

        if x_validation is not None and y_validation is not None:
            validation_probabilities = model.predict_proba(x_validation)
            validation_predictions = model.predict(x_validation)
            row["validation_loss"] = float(
                log_loss(y_validation, validation_probabilities, labels=classes)
            )
            row["validation_accuracy"] = float(
                accuracy_score(y_validation, validation_predictions)
            )

        history.append(row)
        if verbose:
            message = f"Epoch {epoch}/{epochs} - loss: {row['loss']:.4f}"
            if row["validation_loss"] is not None:
                message += f" - val_loss: {row['validation_loss']:.4f}"
            print(message, flush=True)

    return history


def build_tensorflow_dense_model(
    input_size: int,
    learning_rate: float = 0.001,
    dropout_rate: float = 0.2,
) -> Any:
    """Create a small dense neural network for binary classification."""
    import tensorflow as tf

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_size,)),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dropout(dropout_rate),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy")],
    )
    return model


def configure_tensorflow() -> Any:
    """Import and configure TensorFlow for small local CPU training runs."""
    import tensorflow as tf

    try:
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        # TensorFlow raises if threading is configured after runtime startup.
        pass

    return tf


def get_positive_class_probabilities(model: Any, x_test: np.ndarray) -> np.ndarray:
    """Return predicted probabilities for class 1."""
    probabilities = model.predict_proba(x_test)
    positive_class_index = list(model.classes_).index(1)
    return probabilities[:, positive_class_index]


def score_probabilities(
    y_test: pd.Series,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate probability outputs as binary predictions."""
    predictions = (probabilities >= threshold).astype(int)
    scores: dict[str, Any] = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }
    if len(set(y_test)) > 1:
        scores["roc_auc"] = float(roc_auc_score(y_test, probabilities))
    return scores


def train_neural_net(
    ticker: str,
    benchmark: str = "SPY",
    horizon: int = 5,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    test_size: float = 0.2,
    validation_size: float = 0.2,
    epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    dropout_rate: float = 0.2,
    random_seed: int = 42,
    verbose: int = 1,
    backend: str = "sklearn",
) -> Path:
    """Train a dense neural network and save a metrics report."""
    ticker = normalize_ticker(ticker)
    benchmark = normalize_ticker(benchmark)
    if backend not in {"sklearn", "tensorflow"}:
        raise ValueError("--backend must be either sklearn or tensorflow.")
    if epochs <= 0:
        raise ValueError("--epochs must be positive.")
    if batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if learning_rate <= 0:
        raise ValueError("--learning-rate must be positive.")
    if not 0 <= dropout_rate < 1:
        raise ValueError("--dropout-rate must be between 0 and 1.")

    np.random.seed(random_seed)

    print("Loading processed feature data...", flush=True)
    feature_path = find_feature_file(processed_dir, ticker, benchmark, horizon)
    data, target_column = load_feature_dataset(feature_path, horizon)
    x_train, x_test, y_train, y_test = split_by_time(data, target_column, test_size)

    print("Scaling features and creating validation split...", flush=True)
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train[FEATURE_COLUMNS])
    x_test_scaled = scaler.transform(x_test[FEATURE_COLUMNS])
    x_fit, x_validation, y_fit, y_validation = split_training_validation(
        x_train_scaled,
        y_train,
        validation_size,
    )

    print(
        f"Building {backend} dense network "
        f"({len(FEATURE_COLUMNS)} inputs -> 32 -> 16 -> 1 output)...",
        flush=True,
    )
    if backend == "tensorflow":
        print("Importing and configuring TensorFlow...", flush=True)
        tf = configure_tensorflow()
        tf.keras.utils.set_random_seed(random_seed)
        model = build_tensorflow_dense_model(
            input_size=len(FEATURE_COLUMNS),
            learning_rate=learning_rate,
            dropout_rate=dropout_rate,
        )
        validation_data = (
            (x_validation, y_validation) if x_validation is not None else None
        )
        print(f"Training for {epochs} epoch(s)...", flush=True)
        fit_history = model.fit(
            x_fit,
            y_fit,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            shuffle=False,
            verbose=verbose,
        )
        print("Scoring held-out test rows...", flush=True)
        probabilities = model.predict(x_test_scaled, verbose=0).reshape(-1)
        training_history = [
            {
                "epoch": epoch + 1,
                "loss": float(fit_history.history["loss"][epoch]),
                "accuracy": float(fit_history.history["accuracy"][epoch]),
                "validation_loss": (
                    float(fit_history.history["val_loss"][epoch])
                    if "val_loss" in fit_history.history
                    else None
                ),
                "validation_accuracy": (
                    float(fit_history.history["val_accuracy"][epoch])
                    if "val_accuracy" in fit_history.history
                    else None
                ),
            }
            for epoch in range(len(fit_history.history["loss"]))
        ]
        architecture = [
            {"layer": "input", "units": len(FEATURE_COLUMNS)},
            {"layer": "dense", "units": 32, "activation": "relu"},
            {"layer": "dropout", "rate": dropout_rate},
            {"layer": "dense", "units": 16, "activation": "relu"},
            {"layer": "dense", "units": 1, "activation": "sigmoid"},
        ]
    else:
        model = build_sklearn_mlp(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            random_seed=random_seed,
            verbose=verbose,
        )
        print(f"Training for {epochs} epoch(s)...", flush=True)
        training_history = train_sklearn_mlp_with_history(
            model=model,
            x_fit=x_fit,
            y_fit=y_fit,
            x_validation=x_validation,
            y_validation=y_validation,
            epochs=epochs,
            verbose=verbose,
        )
        print("Scoring held-out test rows...", flush=True)
        probabilities = get_positive_class_probabilities(model, x_test_scaled)
        architecture = [
            {"layer": "input", "units": len(FEATURE_COLUMNS)},
            {"layer": "dense", "units": 32, "activation": "relu"},
            {"layer": "dense", "units": 16, "activation": "relu"},
            {"layer": "dense", "units": 1, "activation": "logistic"},
        ]

    report: dict[str, Any] = {
        "ticker": ticker,
        "benchmark": benchmark,
        "horizon": horizon,
        "model": "dense_neural_net",
        "backend": backend,
        "feature_file": str(feature_path),
        "features": FEATURE_COLUMNS,
        "architecture": architecture,
        "training": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "dropout_rate": dropout_rate if backend == "tensorflow" else None,
            "random_seed": random_seed,
        },
        "rows": int(len(data)),
        "train_rows": int(len(x_train)),
        "fit_rows": int(len(x_fit)),
        "validation_rows": int(0 if x_validation is None else len(x_validation)),
        "test_rows": int(len(x_test)),
        "train_start": str(data["Date"].iloc[0].date()),
        "train_end": str(data["Date"].iloc[len(x_train) - 1].date()),
        "test_start": str(data["Date"].iloc[len(x_train)].date()),
        "test_end": str(data["Date"].iloc[-1].date()),
        "target_balance": {
            str(label): int(count)
            for label, count in data[target_column].value_counts().sort_index().items()
        },
        "metrics": score_probabilities(y_test, probabilities),
        "training_history": training_history,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"{ticker}_neural_net_vs_{benchmark}_{horizon}d.json"
    history_path = reports_dir / f"{ticker}_neural_net_training_history_vs_{benchmark}_{horizon}d.csv"
    pd.DataFrame(training_history).to_csv(history_path, index=False)
    report["training_history_csv"] = str(history_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved neural network metrics -> {report_path}", flush=True)
    print(f"Saved neural network training history -> {history_path}", flush=True)
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a dense neural network on processed stock features."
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
    parser.add_argument(
        "--validation-size",
        type=float,
        default=0.2,
        help="Fraction of training rows reserved for validation. Default: 0.2.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training passes over the fit data. Default: 50.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Rows processed before each weight update. Default: 32.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
        help="Adam optimizer learning rate. Default: 0.001.",
    )
    parser.add_argument(
        "--dropout-rate",
        type=float,
        default=0.2,
        help=(
            "TensorFlow-only fraction of hidden-layer values dropped during "
            "training. Default: 0.2."
        ),
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for repeatable training. Default: 42.",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        choices=[0, 1, 2],
        default=1,
        help="Training verbosity: 0 silent, 1 or 2 visible progress.",
    )
    parser.add_argument(
        "--backend",
        choices=["sklearn", "tensorflow"],
        default="sklearn",
        help=(
            "Neural network backend. sklearn is faster and avoids TensorFlow "
            "runtime issues; tensorflow keeps the Keras path. Default: sklearn."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report_path = train_neural_net(
        ticker=args.ticker,
        benchmark=args.benchmark,
        horizon=args.horizon,
        processed_dir=args.processed_dir,
        reports_dir=args.reports_dir,
        test_size=args.test_size,
        validation_size=args.validation_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        dropout_rate=args.dropout_rate,
        random_seed=args.random_seed,
        verbose=args.verbose,
        backend=args.backend,
    )


if __name__ == "__main__":
    main()
