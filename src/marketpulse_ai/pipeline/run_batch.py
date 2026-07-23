"""Run the feature, baseline, and backtest pipeline for multiple tickers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from marketpulse_ai.evaluation.backtest import backtest_baselines
from marketpulse_ai.evaluation.backtest_neural_net import backtest_neural_net
from marketpulse_ai.features.build_features import (
    DEFAULT_INPUT_DIR,
    DEFAULT_OUTPUT_DIR,
    build_feature_dataset,
)
from marketpulse_ai.models.train_baseline import (
    DEFAULT_REPORTS_DIR,
    normalize_ticker,
    train_baselines,
)


def discover_tickers(input_dir: Path, benchmark: str) -> list[str]:
    """Discover available raw tickers from downloaded CSV filenames."""
    benchmark = normalize_ticker(benchmark)
    tickers = {
        path.name.split("_", maxsplit=1)[0].upper()
        for path in input_dir.glob("*.csv")
        if "_" in path.name
    }
    return sorted(ticker for ticker in tickers if ticker != benchmark)


def load_json(path: Path) -> dict[str, Any]:
    """Read a JSON report from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def flatten_model_result(
    ticker: str,
    model_name: str,
    model_report: dict[str, Any],
    backtest_report: dict[str, Any],
    baseline_report_path: Path,
    backtest_report_path: Path,
    figure_path: Path,
) -> dict[str, Any]:
    """Convert one ticker/model backtest result into a flat CSV row."""
    classification = model_report["classification_metrics"]
    strategy = model_report["strategy"]
    strategy_gross = model_report["strategy_gross"]
    stock_buy_hold = model_report["stock_buy_hold"]
    benchmark_buy_hold = model_report["benchmark_buy_hold"]
    comparisons = model_report["comparisons"]

    return {
        "ticker": ticker,
        "model": model_name,
        "benchmark": backtest_report["benchmark"],
        "horizon": backtest_report["horizon"],
        "rebalance_every": backtest_report["rebalance_every"],
        "fallback_asset": backtest_report["fallback_asset"],
        "transaction_cost_bps": backtest_report["transaction_cost_bps"],
        "test_start": backtest_report["test_start"],
        "test_end": backtest_report["test_end"],
        "rows": backtest_report["rows"],
        "train_rows": backtest_report["train_rows"],
        "test_rows": backtest_report["test_rows"],
        "classification_accuracy": classification["accuracy"],
        "classification_precision": classification["precision"],
        "classification_recall": classification["recall"],
        "classification_f1": classification["f1"],
        "classification_roc_auc": classification.get("roc_auc"),
        "strategy_total_return": strategy["total_return"],
        "strategy_gross_total_return": strategy_gross["total_return"],
        "strategy_annualized_return": strategy["annualized_return"],
        "strategy_sharpe_ratio": strategy["sharpe_ratio"],
        "strategy_max_drawdown": strategy["max_drawdown"],
        "strategy_win_rate": strategy["win_rate"],
        "stock_buy_hold_total_return": stock_buy_hold["total_return"],
        "stock_buy_hold_sharpe_ratio": stock_buy_hold["sharpe_ratio"],
        "stock_buy_hold_max_drawdown": stock_buy_hold["max_drawdown"],
        "benchmark_buy_hold_total_return": benchmark_buy_hold["total_return"],
        "benchmark_buy_hold_sharpe_ratio": benchmark_buy_hold["sharpe_ratio"],
        "benchmark_buy_hold_max_drawdown": benchmark_buy_hold["max_drawdown"],
        "strategy_minus_stock": comparisons["strategy_minus_stock_return"],
        "strategy_minus_benchmark": comparisons["strategy_minus_benchmark_return"],
        "strategy_beats_stock_return": comparisons["strategy_beats_stock_return"],
        "strategy_beats_benchmark_return": comparisons[
            "strategy_beats_benchmark_return"
        ],
        "strategy_minus_stock_sharpe": comparisons["strategy_minus_stock_sharpe"],
        "strategy_minus_benchmark_sharpe": comparisons[
            "strategy_minus_benchmark_sharpe"
        ],
        "strategy_has_lower_drawdown_than_stock": comparisons[
            "strategy_has_lower_drawdown_than_stock"
        ],
        "strategy_has_lower_drawdown_than_benchmark": comparisons[
            "strategy_has_lower_drawdown_than_benchmark"
        ],
        "trades": model_report["trades"],
        "stock_allocations": model_report["stock_allocations"],
        "fallback_allocations": model_report["fallback_allocations"],
        "allocation_changes": model_report["allocation_changes"],
        "total_transaction_cost": model_report["total_transaction_cost"],
        "baseline_report": str(baseline_report_path),
        "backtest_report": str(backtest_report_path),
        "trade_log": model_report["trade_log"],
        "figure": str(figure_path),
    }


def flatten_neural_backtest_result(
    ticker: str,
    model_report: dict[str, Any],
    backtest_report: dict[str, Any],
    backtest_report_path: Path,
    figure_path: Path,
) -> dict[str, Any]:
    """Convert one neural-net backtest result into a flat CSV row."""
    classification = model_report["classification_metrics"]
    strategy = model_report["strategy"]
    strategy_gross = model_report["strategy_gross"]
    stock_buy_hold = model_report["stock_buy_hold"]
    benchmark_buy_hold = model_report["benchmark_buy_hold"]
    comparisons = model_report["comparisons"]

    return {
        "ticker": ticker,
        "model": "dense_neural_net",
        "backend": backtest_report["backend"],
        "benchmark": backtest_report["benchmark"],
        "horizon": backtest_report["horizon"],
        "rebalance_every": backtest_report["rebalance_every"],
        "fallback_asset": backtest_report["fallback_asset"],
        "transaction_cost_bps": backtest_report["transaction_cost_bps"],
        "confidence_threshold": backtest_report["confidence_threshold"],
        "test_start": backtest_report["test_start"],
        "test_end": backtest_report["test_end"],
        "rows": backtest_report["rows"],
        "train_rows": backtest_report["train_rows"],
        "test_rows": backtest_report["test_rows"],
        "classification_accuracy": classification["accuracy"],
        "classification_precision": classification["precision"],
        "classification_recall": classification["recall"],
        "classification_f1": classification["f1"],
        "classification_roc_auc": classification.get("roc_auc"),
        "strategy_total_return": strategy["total_return"],
        "strategy_gross_total_return": strategy_gross["total_return"],
        "strategy_annualized_return": strategy["annualized_return"],
        "strategy_sharpe_ratio": strategy["sharpe_ratio"],
        "strategy_max_drawdown": strategy["max_drawdown"],
        "strategy_win_rate": strategy["win_rate"],
        "stock_buy_hold_total_return": stock_buy_hold["total_return"],
        "stock_buy_hold_sharpe_ratio": stock_buy_hold["sharpe_ratio"],
        "stock_buy_hold_max_drawdown": stock_buy_hold["max_drawdown"],
        "benchmark_buy_hold_total_return": benchmark_buy_hold["total_return"],
        "benchmark_buy_hold_sharpe_ratio": benchmark_buy_hold["sharpe_ratio"],
        "benchmark_buy_hold_max_drawdown": benchmark_buy_hold["max_drawdown"],
        "strategy_minus_stock": comparisons["strategy_minus_stock_return"],
        "strategy_minus_benchmark": comparisons["strategy_minus_benchmark_return"],
        "strategy_beats_stock_return": comparisons["strategy_beats_stock_return"],
        "strategy_beats_benchmark_return": comparisons[
            "strategy_beats_benchmark_return"
        ],
        "strategy_minus_stock_sharpe": comparisons["strategy_minus_stock_sharpe"],
        "strategy_minus_benchmark_sharpe": comparisons[
            "strategy_minus_benchmark_sharpe"
        ],
        "strategy_has_lower_drawdown_than_stock": comparisons[
            "strategy_has_lower_drawdown_than_stock"
        ],
        "strategy_has_lower_drawdown_than_benchmark": comparisons[
            "strategy_has_lower_drawdown_than_benchmark"
        ],
        "trades": model_report["trades"],
        "stock_allocations": model_report["stock_allocations"],
        "fallback_allocations": model_report["fallback_allocations"],
        "allocation_changes": model_report["allocation_changes"],
        "total_transaction_cost": model_report["total_transaction_cost"],
        "backtest_report": str(backtest_report_path),
        "trade_log": model_report["trade_log"],
        "figure": str(figure_path),
    }


def run_one_ticker(
    ticker: str,
    benchmark: str,
    horizon: int,
    input_dir: Path,
    processed_dir: Path,
    reports_dir: Path,
    test_size: float,
    rebalance_every: int | None,
    fallback_asset: str,
    transaction_cost_bps: float,
    skip_baseline: bool,
) -> list[dict[str, Any]]:
    """Run the full local pipeline for one ticker and return flat result rows."""
    ticker = normalize_ticker(ticker)
    build_feature_dataset(
        ticker=ticker,
        benchmark=benchmark,
        input_dir=input_dir,
        output_dir=processed_dir,
        horizon=horizon,
    )

    if not skip_baseline:
        baseline_report_path = train_baselines(
            ticker=ticker,
            benchmark=benchmark,
            horizon=horizon,
            processed_dir=processed_dir,
            reports_dir=reports_dir,
            test_size=test_size,
        )
    else:
        baseline_report_path = reports_dir / f"{ticker}_baseline_vs_{benchmark}_{horizon}d.json"

    backtest_report_path, figure_path = backtest_baselines(
        ticker=ticker,
        benchmark=benchmark,
        horizon=horizon,
        processed_dir=processed_dir,
        reports_dir=reports_dir,
        test_size=test_size,
        rebalance_every=rebalance_every,
        fallback_asset=fallback_asset,
        transaction_cost_bps=transaction_cost_bps,
    )
    backtest_report = load_json(backtest_report_path)

    return [
        flatten_model_result(
            ticker=ticker,
            model_name=model_name,
            model_report=model_report,
            backtest_report=backtest_report,
            baseline_report_path=baseline_report_path,
            backtest_report_path=backtest_report_path,
            figure_path=figure_path,
        )
        for model_name, model_report in backtest_report["models"].items()
    ]


def run_one_neural_ticker(
    ticker: str,
    benchmark: str,
    horizon: int,
    processed_dir: Path,
    reports_dir: Path,
    test_size: float,
    rebalance_every: int | None,
    fallback_asset: str,
    transaction_cost_bps: float,
    confidence_threshold: float,
    neural_epochs: int,
    neural_batch_size: int,
    neural_learning_rate: float,
) -> dict[str, Any]:
    """Run the neural-net backtest for one ticker and return one flat row."""
    ticker = normalize_ticker(ticker)
    report_path, figure_path = backtest_neural_net(
        ticker=ticker,
        benchmark=benchmark,
        horizon=horizon,
        processed_dir=processed_dir,
        reports_dir=reports_dir,
        test_size=test_size,
        rebalance_every=rebalance_every,
        fallback_asset=fallback_asset,
        transaction_cost_bps=transaction_cost_bps,
        confidence_threshold=confidence_threshold,
        epochs=neural_epochs,
        batch_size=neural_batch_size,
        learning_rate=neural_learning_rate,
        verbose=0,
    )
    report = load_json(report_path)
    model_report = report["models"]["dense_neural_net"]
    return flatten_neural_backtest_result(
        ticker=ticker,
        model_report=model_report,
        backtest_report=report,
        backtest_report_path=report_path,
        figure_path=figure_path,
    )


def run_batch(
    tickers: list[str],
    benchmark: str = "SPY",
    horizon: int = 5,
    input_dir: Path = DEFAULT_INPUT_DIR,
    processed_dir: Path = DEFAULT_OUTPUT_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    test_size: float = 0.2,
    rebalance_every: int | None = None,
    fallback_asset: str = "benchmark",
    transaction_cost_bps: float = 0.0,
    skip_baseline: bool = False,
    include_neural: bool = False,
    neural_confidence_threshold: float = 0.5,
    neural_epochs: int = 50,
    neural_batch_size: int = 256,
    neural_learning_rate: float = 0.001,
) -> tuple[Path, Path, Path]:
    """Run the pipeline across tickers and save combined reports."""
    benchmark = normalize_ticker(benchmark)
    tickers = [normalize_ticker(ticker) for ticker in tickers]
    reports_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    neural_rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    neural_failures: list[dict[str, str]] = []

    for ticker in tickers:
        print(f"Running batch pipeline for {ticker} vs {benchmark}")
        try:
            rows.extend(
                run_one_ticker(
                    ticker=ticker,
                    benchmark=benchmark,
                    horizon=horizon,
                    input_dir=input_dir,
                    processed_dir=processed_dir,
                    reports_dir=reports_dir,
                    test_size=test_size,
                    rebalance_every=rebalance_every,
                    fallback_asset=fallback_asset,
                    transaction_cost_bps=transaction_cost_bps,
                    skip_baseline=skip_baseline,
                )
            )
        except Exception as exc:
            print(f"Failed {ticker}: {exc}")
            failures.append({"ticker": ticker, "error": str(exc)})

        if include_neural:
            print(
                "Running neural-net backtest for "
                f"{ticker} vs {benchmark} at threshold {neural_confidence_threshold:.2f}"
            )
            try:
                neural_rows.append(
                    run_one_neural_ticker(
                        ticker=ticker,
                        benchmark=benchmark,
                        horizon=horizon,
                        processed_dir=processed_dir,
                        reports_dir=reports_dir,
                        test_size=test_size,
                        rebalance_every=rebalance_every,
                        fallback_asset=fallback_asset,
                        transaction_cost_bps=transaction_cost_bps,
                        confidence_threshold=neural_confidence_threshold,
                        neural_epochs=neural_epochs,
                        neural_batch_size=neural_batch_size,
                        neural_learning_rate=neural_learning_rate,
                    )
                )
            except Exception as exc:
                print(f"Failed neural-net {ticker}: {exc}")
                neural_failures.append({"ticker": ticker, "error": str(exc)})

    if rows:
        results = pd.DataFrame(rows).sort_values(
            by=["strategy_minus_benchmark", "strategy_sharpe_ratio"],
            ascending=[False, False],
        )
    else:
        results = pd.DataFrame()

    suffix = f"vs_{benchmark}_{horizon}d"
    summary_path = reports_dir / f"batch_results_{suffix}.csv"
    stock_comparison_path = reports_dir / f"batch_stock_comparison_{suffix}.csv"
    neural_summary_path = reports_dir / f"batch_neural_net_results_{suffix}.csv"
    status_path = reports_dir / f"batch_status_{suffix}.json"
    results.to_csv(summary_path, index=False)
    if neural_rows:
        neural_results = pd.DataFrame(neural_rows).sort_values(
            by=["strategy_minus_benchmark", "strategy_sharpe_ratio"],
            ascending=[False, False],
        )
    else:
        neural_results = pd.DataFrame()
    neural_results.to_csv(neural_summary_path, index=False)
    if not results.empty:
        stock_comparison = results.sort_values(
            by=[
                "strategy_beats_stock_return",
                "strategy_minus_stock",
                "strategy_has_lower_drawdown_than_stock",
                "strategy_sharpe_ratio",
            ],
            ascending=[False, False, False, False],
        )
    else:
        stock_comparison = results
    stock_comparison.to_csv(stock_comparison_path, index=False)
    status_path.write_text(
        json.dumps(
            {
                "benchmark": benchmark,
                "horizon": horizon,
                "tickers_requested": tickers,
                "tickers_completed": sorted({row["ticker"] for row in rows}),
                "neural_tickers_completed": sorted(
                    {row["ticker"] for row in neural_rows}
                ),
                "failures": failures,
                "neural_failures": neural_failures,
                "summary_csv": str(summary_path),
                "stock_comparison_csv": str(stock_comparison_path),
                "neural_summary_csv": str(neural_summary_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary_path, stock_comparison_path, status_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MarketPulse feature, baseline, and backtest steps for many tickers."
    )
    parser.add_argument(
        "tickers",
        nargs="*",
        help="Ticker symbols to process. If omitted, raw CSV files are discovered.",
    )
    parser.add_argument(
        "--benchmark",
        default="SPY",
        help="Benchmark ticker used for outperformance targets. Default: SPY.",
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
        "--processed-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where processed feature CSVs will be written.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Directory where reports will be written.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of latest rows reserved for testing. Default: 0.2.",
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
        help="Approximate cost in basis points when selected allocation changes.",
    )
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Skip the separate baseline metrics report and only run the backtest.",
    )
    parser.add_argument(
        "--include-neural",
        action="store_true",
        help="Also train and backtest the dense neural network for each ticker.",
    )
    parser.add_argument(
        "--neural-confidence-threshold",
        type=float,
        default=0.5,
        help="Minimum neural-net probability required to hold the stock. Default: 0.5.",
    )
    parser.add_argument(
        "--neural-epochs",
        type=int,
        default=50,
        help="Training epochs for the dense neural net. Default: 50.",
    )
    parser.add_argument(
        "--neural-batch-size",
        type=int,
        default=256,
        help="Batch size for the dense neural net. Default: 256.",
    )
    parser.add_argument(
        "--neural-learning-rate",
        type=float,
        default=0.001,
        help="Learning rate for the dense neural net. Default: 0.001.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tickers = args.tickers or discover_tickers(args.input_dir, args.benchmark)
    if not tickers:
        raise ValueError(
            "No tickers supplied or discovered. Download raw CSVs or pass tickers explicitly."
        )

    summary_path, stock_comparison_path, status_path = run_batch(
        tickers=tickers,
        benchmark=args.benchmark,
        horizon=args.horizon,
        input_dir=args.input_dir,
        processed_dir=args.processed_dir,
        reports_dir=args.reports_dir,
        test_size=args.test_size,
        rebalance_every=args.rebalance_every,
        fallback_asset=args.fallback_asset,
        transaction_cost_bps=args.transaction_cost_bps,
        skip_baseline=args.skip_baseline,
        include_neural=args.include_neural,
        neural_confidence_threshold=args.neural_confidence_threshold,
        neural_epochs=args.neural_epochs,
        neural_batch_size=args.neural_batch_size,
        neural_learning_rate=args.neural_learning_rate,
    )
    print(f"Saved batch summary -> {summary_path}")
    print(f"Saved stock comparison -> {stock_comparison_path}")
    status = load_json(status_path)
    print(f"Saved neural-net summary -> {status['neural_summary_csv']}")
    print(f"Saved batch status -> {status_path}")


if __name__ == "__main__":
    main()
