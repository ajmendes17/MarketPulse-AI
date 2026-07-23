"""Run neural-net backtests across confidence thresholds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from marketpulse_ai.evaluation.backtest import (
    DEFAULT_PROCESSED_DIR,
    DEFAULT_REPORTS_DIR,
)
from marketpulse_ai.evaluation.backtest_neural_net import backtest_neural_net
from marketpulse_ai.models.train_baseline import normalize_ticker


DEFAULT_THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70]


def discover_processed_tickers(
    processed_dir: Path,
    benchmark: str,
    horizon: int,
) -> list[str]:
    """Discover tickers from processed feature files."""
    benchmark = normalize_ticker(benchmark)
    suffix = f"_features_vs_{benchmark}_{horizon}d.csv"
    tickers = [
        path.name.removesuffix(suffix)
        for path in processed_dir.glob(f"*{suffix}")
    ]
    return sorted(ticker for ticker in tickers if ticker and ticker != benchmark)


def load_json(path: Path) -> dict[str, Any]:
    """Read a JSON report from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def flatten_sweep_result(
    report: dict[str, Any],
    report_path: Path,
    figure_path: Path,
) -> dict[str, Any]:
    """Convert one neural threshold backtest into a CSV row."""
    model_report = report["models"]["dense_neural_net"]
    classification = model_report["classification_metrics"]
    strategy = model_report["strategy"]
    stock_buy_hold = model_report["stock_buy_hold"]
    benchmark_buy_hold = model_report["benchmark_buy_hold"]
    comparisons = model_report["comparisons"]

    return {
        "ticker": report["ticker"],
        "model": "dense_neural_net",
        "backend": report["backend"],
        "benchmark": report["benchmark"],
        "horizon": report["horizon"],
        "confidence_threshold": report["confidence_threshold"],
        "transaction_cost_bps": report["transaction_cost_bps"],
        "fallback_asset": report["fallback_asset"],
        "test_start": report["test_start"],
        "test_end": report["test_end"],
        "test_rows": report["test_rows"],
        "classification_accuracy": classification["accuracy"],
        "classification_precision": classification["precision"],
        "classification_recall": classification["recall"],
        "classification_f1": classification["f1"],
        "classification_roc_auc": classification.get("roc_auc"),
        "strategy_total_return": strategy["total_return"],
        "strategy_annualized_return": strategy["annualized_return"],
        "strategy_sharpe_ratio": strategy["sharpe_ratio"],
        "strategy_max_drawdown": strategy["max_drawdown"],
        "strategy_win_rate": strategy["win_rate"],
        "stock_buy_hold_total_return": stock_buy_hold["total_return"],
        "benchmark_buy_hold_total_return": benchmark_buy_hold["total_return"],
        "strategy_minus_stock": comparisons["strategy_minus_stock_return"],
        "strategy_minus_benchmark": comparisons["strategy_minus_benchmark_return"],
        "strategy_beats_stock_return": comparisons["strategy_beats_stock_return"],
        "strategy_beats_benchmark_return": comparisons[
            "strategy_beats_benchmark_return"
        ],
        "trades": model_report["trades"],
        "stock_allocations": model_report["stock_allocations"],
        "fallback_allocations": model_report["fallback_allocations"],
        "allocation_changes": model_report["allocation_changes"],
        "total_transaction_cost": model_report["total_transaction_cost"],
        "training_history_csv": report["training_history_csv"],
        "backtest_report": str(report_path),
        "trade_log": model_report["trade_log"],
        "figure": str(figure_path),
    }


def run_threshold_sweep(
    tickers: list[str],
    thresholds: list[float] | None = None,
    benchmark: str = "SPY",
    horizon: int = 5,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    test_size: float = 0.2,
    validation_size: float = 0.2,
    rebalance_every: int | None = None,
    fallback_asset: str = "benchmark",
    transaction_cost_bps: float = 0.0,
    epochs: int = 50,
    batch_size: int = 256,
    learning_rate: float = 0.001,
    random_seed: int = 42,
) -> Path:
    """Run neural-net backtests for every ticker/threshold pair."""
    benchmark = normalize_ticker(benchmark)
    thresholds = thresholds or DEFAULT_THRESHOLDS
    tickers = [normalize_ticker(ticker) for ticker in tickers]
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str | float]] = []

    for ticker in tickers:
        for threshold in thresholds:
            print(f"Sweeping {ticker} threshold {threshold:.2f}")
            try:
                report_path, figure_path = backtest_neural_net(
                    ticker=ticker,
                    benchmark=benchmark,
                    horizon=horizon,
                    processed_dir=processed_dir,
                    reports_dir=reports_dir,
                    test_size=test_size,
                    validation_size=validation_size,
                    rebalance_every=rebalance_every,
                    fallback_asset=fallback_asset,
                    transaction_cost_bps=transaction_cost_bps,
                    confidence_threshold=threshold,
                    epochs=epochs,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                    random_seed=random_seed,
                    verbose=0,
                )
                rows.append(
                    flatten_sweep_result(
                        report=load_json(report_path),
                        report_path=report_path,
                        figure_path=figure_path,
                    )
                )
            except Exception as exc:
                print(f"Failed {ticker} threshold {threshold:.2f}: {exc}")
                failures.append(
                    {"ticker": ticker, "threshold": threshold, "error": str(exc)}
                )

    reports_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"vs_{benchmark}_{horizon}d"
    sweep_path = reports_dir / f"neural_threshold_sweep_{suffix}.csv"
    status_path = reports_dir / f"neural_threshold_sweep_status_{suffix}.json"

    if rows:
        results = pd.DataFrame(rows).sort_values(
            by=["ticker", "strategy_total_return"],
            ascending=[True, False],
        )
    else:
        results = pd.DataFrame()
    results.to_csv(sweep_path, index=False)
    status_path.write_text(
        json.dumps(
            {
                "benchmark": benchmark,
                "horizon": horizon,
                "tickers_requested": tickers,
                "thresholds": thresholds,
                "failures": failures,
                "sweep_csv": str(sweep_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return sweep_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep neural-net confidence thresholds across one or more tickers."
    )
    parser.add_argument(
        "tickers",
        nargs="*",
        help="Ticker symbols to sweep. If omitted, processed feature files are discovered.",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=DEFAULT_THRESHOLDS,
        help="Confidence thresholds to test. Default: 0.50 0.55 0.60 0.65 0.70.",
    )
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--rebalance-every", type=int)
    parser.add_argument(
        "--fallback-asset",
        choices=["benchmark", "cash"],
        default="benchmark",
    )
    parser.add_argument("--transaction-cost-bps", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--random-seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tickers = args.tickers or discover_processed_tickers(
        processed_dir=args.processed_dir,
        benchmark=args.benchmark,
        horizon=args.horizon,
    )
    if not tickers:
        raise ValueError(
            "No tickers supplied or discovered. Build feature files first or pass tickers."
        )

    sweep_path = run_threshold_sweep(
        tickers=tickers,
        thresholds=args.thresholds,
        benchmark=args.benchmark,
        horizon=args.horizon,
        processed_dir=args.processed_dir,
        reports_dir=args.reports_dir,
        test_size=args.test_size,
        validation_size=args.validation_size,
        rebalance_every=args.rebalance_every,
        fallback_asset=args.fallback_asset,
        transaction_cost_bps=args.transaction_cost_bps,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        random_seed=args.random_seed,
    )
    print(f"Saved threshold sweep -> {sweep_path}")


if __name__ == "__main__":
    main()
