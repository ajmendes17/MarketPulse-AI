"""Backtest dense neural-network stock outperformance signals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from marketpulse_ai.evaluation.backtest import (
    DEFAULT_PROCESSED_DIR,
    DEFAULT_REPORTS_DIR,
    build_summary_rows,
    build_trade_log,
    compare_to_buy_hold,
    plot_equity_curves,
    score_signal_predictions,
    summarize_return_series,
    validate_confidence_threshold,
)
from marketpulse_ai.features.build_features import FEATURE_COLUMNS
from marketpulse_ai.models.train_baseline import (
    find_feature_file,
    load_feature_dataset,
    normalize_ticker,
    split_by_time,
)
from marketpulse_ai.models.train_neural_net import (
    build_sklearn_mlp,
    get_positive_class_probabilities,
    split_training_validation,
    train_sklearn_mlp_with_history,
)


MODEL_NAME = "dense_neural_net"


def summarize_neural_backtest(
    y_test: pd.Series,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    trade_log: pd.DataFrame,
    ticker: str,
    benchmark: str,
    horizon: int,
    reports_dir: Path,
    rebalance_every: int,
    fallback_asset: str,
    confidence_threshold: float,
    threshold_suffix: str,
) -> dict[str, Any]:
    """Persist the neural-net trade log and return its report section."""
    trade_log_path = (
        reports_dir
        / f"{ticker}_{MODEL_NAME}_backtest_vs_{benchmark}_{horizon}d_{threshold_suffix}.csv"
    )
    trade_log.to_csv(trade_log_path, index=False)

    model_report = {
        "classification_metrics": score_signal_predictions(
            y_test=y_test,
            predictions=predictions,
            probabilities=probabilities,
            confidence_threshold=confidence_threshold,
        ),
        "strategy": summarize_return_series(
            trade_log["strategy_return"],
            trading_days_per_period=rebalance_every,
        ),
        "strategy_gross": summarize_return_series(
            trade_log["strategy_gross_return"],
            trading_days_per_period=rebalance_every,
        ),
        "stock_buy_hold": summarize_return_series(
            trade_log["stock_buy_hold_return"],
            trading_days_per_period=rebalance_every,
        ),
        "benchmark_buy_hold": summarize_return_series(
            trade_log["benchmark_buy_hold_return"],
            trading_days_per_period=rebalance_every,
        ),
        "trades": int(len(trade_log)),
        "stock_allocations": int((trade_log["selected_asset"] == "stock").sum()),
        "fallback_allocations": int(
            (trade_log["selected_asset"] == fallback_asset).sum()
        ),
        "allocation_changes": int(trade_log["allocation_changed"].sum()),
        "total_transaction_cost": float(trade_log["transaction_cost"].sum()),
        "confidence_threshold": confidence_threshold,
        "trade_log": str(trade_log_path),
    }
    model_report["comparisons"] = compare_to_buy_hold(
        strategy=model_report["strategy"],
        stock_buy_hold=model_report["stock_buy_hold"],
        benchmark_buy_hold=model_report["benchmark_buy_hold"],
    )
    return model_report


def backtest_neural_net(
    ticker: str,
    benchmark: str = "SPY",
    horizon: int = 5,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    test_size: float = 0.2,
    validation_size: float = 0.2,
    rebalance_every: int | None = None,
    fallback_asset: str = "benchmark",
    transaction_cost_bps: float = 0.0,
    confidence_threshold: float = 0.5,
    epochs: int = 50,
    batch_size: int = 256,
    learning_rate: float = 0.001,
    random_seed: int = 42,
    verbose: int = 0,
) -> tuple[Path, Path]:
    """Train and backtest a dense sklearn neural network."""
    ticker = normalize_ticker(ticker)
    benchmark = normalize_ticker(benchmark)
    rebalance_every = rebalance_every or horizon
    validate_confidence_threshold(confidence_threshold)

    np.random.seed(random_seed)

    feature_path = find_feature_file(processed_dir, ticker, benchmark, horizon)
    data, target_column = load_feature_dataset(feature_path, horizon)
    x_train, x_test, y_train, y_test = split_by_time(data, target_column, test_size)
    test_data = data.loc[x_test.index].copy()

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train[FEATURE_COLUMNS])
    x_test_scaled = scaler.transform(x_test[FEATURE_COLUMNS])
    x_fit, x_validation, y_fit, y_validation = split_training_validation(
        x_train_scaled,
        y_train,
        validation_size,
    )

    model = build_sklearn_mlp(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        random_seed=random_seed,
        verbose=verbose,
    )
    training_history = train_sklearn_mlp_with_history(
        model=model,
        x_fit=x_fit,
        y_fit=y_fit,
        x_validation=x_validation,
        y_validation=y_validation,
        epochs=epochs,
        verbose=verbose,
    )

    probabilities = get_positive_class_probabilities(model, x_test_scaled)
    predictions = (probabilities >= 0.5).astype(int)
    trade_log = build_trade_log(
        test_data=test_data,
        predictions=predictions,
        probabilities=probabilities,
        horizon=horizon,
        rebalance_every=rebalance_every,
        fallback_asset=fallback_asset,
        transaction_cost_bps=transaction_cost_bps,
        confidence_threshold=confidence_threshold,
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    threshold_suffix = f"threshold_{confidence_threshold:.2f}".replace(".", "p")
    report: dict[str, Any] = {
        "ticker": ticker,
        "benchmark": benchmark,
        "horizon": horizon,
        "rebalance_every": rebalance_every,
        "fallback_asset": fallback_asset,
        "transaction_cost_bps": transaction_cost_bps,
        "confidence_threshold": confidence_threshold,
        "backend": "sklearn",
        "feature_file": str(feature_path),
        "features": FEATURE_COLUMNS,
        "architecture": [
            {"layer": "input", "units": len(FEATURE_COLUMNS)},
            {"layer": "dense", "units": 32, "activation": "relu"},
            {"layer": "dense", "units": 16, "activation": "relu"},
            {"layer": "dense", "units": 1, "activation": "logistic"},
        ],
        "training": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "random_seed": random_seed,
        },
        "rows": int(len(data)),
        "train_rows": int(len(x_train)),
        "fit_rows": int(len(x_fit)),
        "validation_rows": int(0 if x_validation is None else len(x_validation)),
        "test_rows": int(len(x_test)),
        "test_start": str(test_data["Date"].iloc[0].date()),
        "test_end": str(test_data["Date"].iloc[-1].date()),
        "note": (
            "This is an educational neural-network backtest over the held-out "
            "test period. It ignores taxes, slippage, and position sizing. "
            "Transaction costs are approximate and are charged when the "
            "selected allocation changes."
        ),
        "models": {},
    }
    history_path = (
        reports_dir
        / f"{ticker}_neural_net_training_history_vs_{benchmark}_{horizon}d_{threshold_suffix}.csv"
    )
    pd.DataFrame(training_history).to_csv(history_path, index=False)
    report["training_history"] = training_history
    report["training_history_csv"] = str(history_path)
    report["models"][MODEL_NAME] = summarize_neural_backtest(
        y_test=y_test,
        predictions=predictions,
        probabilities=probabilities,
        trade_log=trade_log,
        ticker=ticker,
        benchmark=benchmark,
        horizon=horizon,
        reports_dir=reports_dir,
        rebalance_every=rebalance_every,
        fallback_asset=fallback_asset,
        confidence_threshold=confidence_threshold,
        threshold_suffix=threshold_suffix,
    )

    summary_path = (
        reports_dir
        / f"{ticker}_neural_net_backtest_summary_vs_{benchmark}_{horizon}d_{threshold_suffix}.csv"
    )
    pd.DataFrame(build_summary_rows(report)).to_csv(summary_path, index=False)

    figure_path = (
        reports_dir
        / "figures"
        / f"{ticker}_neural_net_backtest_vs_{benchmark}_{horizon}d_{threshold_suffix}.png"
    )
    plot_equity_curves(
        model_trade_logs={MODEL_NAME: trade_log},
        output_path=figure_path,
        ticker=ticker,
        benchmark=benchmark,
    )

    report_path = (
        reports_dir
        / f"{ticker}_neural_net_backtest_vs_{benchmark}_{horizon}d_{threshold_suffix}.json"
    )
    report["summary_csv"] = str(summary_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report_path, figure_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backtest dense neural-network stock outperformance signals."
    )
    parser.add_argument("ticker", help="Stock ticker to backtest, such as AAPL.")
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
        help="Directory where backtest reports will be written.",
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
        "--rebalance-every",
        type=int,
        help="Trading-day spacing between trades. Defaults to --horizon.",
    )
    parser.add_argument(
        "--fallback-asset",
        choices=["benchmark", "cash"],
        default="benchmark",
        help="Asset to hold when the model does not predict stock outperformance.",
    )
    parser.add_argument(
        "--transaction-cost-bps",
        type=float,
        default=0.0,
        help="Approximate cost in basis points when the selected allocation changes.",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.5,
        help="Minimum neural-net probability required to hold the stock. Default: 0.5.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of neural-net training passes over the fit data. Default: 50.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Rows processed before each weight update. Default: 256.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
        help="Adam optimizer learning rate. Default: 0.001.",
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
        default=0,
        help="Training verbosity. Default: 0.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report_path, figure_path = backtest_neural_net(
        ticker=args.ticker,
        benchmark=args.benchmark,
        horizon=args.horizon,
        processed_dir=args.processed_dir,
        reports_dir=args.reports_dir,
        test_size=args.test_size,
        validation_size=args.validation_size,
        rebalance_every=args.rebalance_every,
        fallback_asset=args.fallback_asset,
        transaction_cost_bps=args.transaction_cost_bps,
        confidence_threshold=args.confidence_threshold,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        random_seed=args.random_seed,
        verbose=args.verbose,
    )
    print(f"Saved neural-net backtest report -> {report_path}")
    print(f"Saved neural-net equity curve -> {figure_path}")


if __name__ == "__main__":
    main()
