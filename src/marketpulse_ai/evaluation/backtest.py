"""Backtest model-generated stock outperformance signals."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "marketpulse-matplotlib"),
)

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from marketpulse_ai.models.train_baseline import (
    FEATURE_COLUMNS,
    build_models,
    find_feature_file,
    load_feature_dataset,
    normalize_ticker,
    score_model,
    split_by_time,
)


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
TRADING_DAYS_PER_YEAR = 252
VALID_FALLBACK_ASSETS = {"benchmark", "cash"}


def annualized_return(
    total_return: float,
    periods: int,
    trading_days_per_period: int,
) -> float:
    """Convert period returns into a rough annualized return."""
    if periods <= 0:
        return 0.0

    years = periods * trading_days_per_period / TRADING_DAYS_PER_YEAR
    if years <= 0:
        return 0.0
    if total_return <= -1:
        return -1.0
    return (1 + total_return) ** (1 / years) - 1


def sharpe_ratio(returns: pd.Series, trading_days_per_period: int) -> float:
    """Calculate a simple annualized Sharpe ratio with a 0% risk-free rate."""
    returns = returns.dropna()
    if returns.empty or returns.std(ddof=1) == 0:
        return 0.0

    periods_per_year = TRADING_DAYS_PER_YEAR / trading_days_per_period
    return float(returns.mean() / returns.std(ddof=1) * np.sqrt(periods_per_year))


def max_drawdown(cumulative_return: pd.Series) -> float:
    """Calculate maximum drawdown from a cumulative return series."""
    if cumulative_return.empty:
        return 0.0

    equity = 1 + cumulative_return
    running_peak = equity.cummax()
    drawdown = equity / running_peak - 1
    return float(drawdown.min())


def drawdown_series(cumulative_return: pd.Series) -> pd.Series:
    """Calculate drawdown at each point in a cumulative return series."""
    equity = 1 + cumulative_return
    return equity / equity.cummax() - 1


def summarize_return_series(
    returns: pd.Series,
    trading_days_per_period: int,
) -> dict[str, float]:
    """Summarize a sequence of strategy or benchmark returns."""
    returns = returns.dropna()
    cumulative_return = (1 + returns).cumprod() - 1
    total_return = float(cumulative_return.iloc[-1]) if not cumulative_return.empty else 0.0
    winning_returns = returns[returns > 0]
    losing_returns = returns[returns < 0]

    return {
        "total_return": total_return,
        "annualized_return": annualized_return(
            total_return=total_return,
            periods=len(returns),
            trading_days_per_period=trading_days_per_period,
        ),
        "sharpe_ratio": sharpe_ratio(
            returns=returns,
            trading_days_per_period=trading_days_per_period,
        ),
        "max_drawdown": max_drawdown(cumulative_return),
        "win_rate": float((returns > 0).mean()) if len(returns) else 0.0,
        "average_return": float(returns.mean()) if len(returns) else 0.0,
        "average_win": float(winning_returns.mean()) if len(winning_returns) else 0.0,
        "average_loss": float(losing_returns.mean()) if len(losing_returns) else 0.0,
        "best_period": float(returns.max()) if len(returns) else 0.0,
        "worst_period": float(returns.min()) if len(returns) else 0.0,
        "periods": int(len(returns)),
    }


def calculate_turnover_costs(
    selected_assets: pd.Series,
    transaction_cost_bps: float,
) -> pd.Series:
    """Charge costs on the first allocation and each allocation change."""
    if transaction_cost_bps < 0:
        raise ValueError("--transaction-cost-bps cannot be negative.")

    transaction_cost = transaction_cost_bps / 10_000
    allocation_changed = selected_assets.ne(selected_assets.shift(1))
    return allocation_changed.astype(float) * transaction_cost


def validate_confidence_threshold(confidence_threshold: float) -> None:
    """Validate a probability cutoff used for trading signals."""
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("--confidence-threshold must be between 0 and 1.")


def score_signal_predictions(
    y_test: pd.Series,
    predictions: np.ndarray,
    probabilities: np.ndarray | None,
    confidence_threshold: float,
) -> dict[str, Any]:
    """Evaluate the exact binary signals used by the backtest."""
    if probabilities is not None:
        signal_predictions = (probabilities >= confidence_threshold).astype(int)
    else:
        signal_predictions = predictions

    scores: dict[str, Any] = {
        "threshold": float(confidence_threshold),
        "accuracy": float(accuracy_score(y_test, signal_predictions)),
        "precision": float(
            precision_score(y_test, signal_predictions, zero_division=0)
        ),
        "recall": float(recall_score(y_test, signal_predictions, zero_division=0)),
        "f1": float(f1_score(y_test, signal_predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, signal_predictions).tolist(),
    }
    if probabilities is not None and len(set(y_test)) > 1:
        scores["roc_auc"] = float(roc_auc_score(y_test, probabilities))
    return scores


def build_trade_log(
    test_data: pd.DataFrame,
    predictions: np.ndarray,
    probabilities: np.ndarray | None,
    horizon: int,
    rebalance_every: int,
    fallback_asset: str,
    transaction_cost_bps: float,
    confidence_threshold: float = 0.5,
) -> pd.DataFrame:
    """Create non-overlapping trades from model predictions."""
    if fallback_asset not in VALID_FALLBACK_ASSETS:
        raise ValueError("--fallback-asset must be either benchmark or cash.")
    validate_confidence_threshold(confidence_threshold)

    stock_return_column = f"forward_return_{horizon}d"
    benchmark_return_column = f"benchmark_forward_return_{horizon}d"

    trades = test_data.copy()
    trades["model_prediction"] = predictions
    trades["confidence_threshold"] = confidence_threshold
    if probabilities is not None:
        trades["probability_outperform"] = probabilities
        trades["prediction"] = (probabilities >= confidence_threshold).astype(int)
    else:
        trades["prediction"] = predictions

    trades = trades.iloc[::rebalance_every].copy()
    trades["selected_asset"] = np.where(trades["prediction"] == 1, "stock", fallback_asset)
    fallback_return = (
        trades[benchmark_return_column] if fallback_asset == "benchmark" else 0.0
    )
    trades["strategy_gross_return"] = np.where(
        trades["prediction"] == 1,
        trades[stock_return_column],
        fallback_return,
    )
    trades["transaction_cost"] = calculate_turnover_costs(
        trades["selected_asset"],
        transaction_cost_bps=transaction_cost_bps,
    )
    trades["allocation_changed"] = trades["selected_asset"].ne(
        trades["selected_asset"].shift(1)
    )
    trades["strategy_return"] = trades["strategy_gross_return"] - trades["transaction_cost"]
    trades["stock_buy_hold_return"] = trades[stock_return_column]
    trades["benchmark_buy_hold_return"] = trades[benchmark_return_column]
    trades["cash_return"] = 0.0

    trades["strategy_cumulative_return"] = (1 + trades["strategy_return"]).cumprod() - 1
    trades["stock_cumulative_return"] = (1 + trades["stock_buy_hold_return"]).cumprod() - 1
    trades["benchmark_cumulative_return"] = (
        1 + trades["benchmark_buy_hold_return"]
    ).cumprod() - 1
    trades["cash_cumulative_return"] = 0.0
    trades["strategy_drawdown"] = drawdown_series(trades["strategy_cumulative_return"])
    trades["stock_drawdown"] = drawdown_series(trades["stock_cumulative_return"])
    trades["benchmark_drawdown"] = drawdown_series(
        trades["benchmark_cumulative_return"]
    )
    return trades.reset_index(drop=True)


def predict_probabilities(model: Any, x_test: pd.DataFrame) -> np.ndarray | None:
    """Return positive-class probabilities when a model supports them."""
    if not hasattr(model, "predict_proba"):
        return None
    return model.predict_proba(x_test)[:, 1]


def summarize_model_backtest(
    model: Any,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    trade_log: pd.DataFrame,
    model_name: str,
    ticker: str,
    benchmark: str,
    horizon: int,
    reports_dir: Path,
    rebalance_every: int,
    fallback_asset: str,
    predictions: np.ndarray,
    probabilities: np.ndarray | None,
    confidence_threshold: float,
) -> dict[str, Any]:
    """Persist a model trade log and return its report section."""
    trade_log_path = (
        reports_dir / f"{ticker}_{model_name}_backtest_vs_{benchmark}_{horizon}d.csv"
    )
    trade_log.to_csv(trade_log_path, index=False)

    model_report = {
        "classification_metrics": score_signal_predictions(
            y_test=y_test,
            predictions=predictions,
            probabilities=probabilities,
            confidence_threshold=confidence_threshold,
        ),
        "default_model_metrics": score_model(model, x_test, y_test),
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


def compare_to_buy_hold(
    strategy: dict[str, float],
    stock_buy_hold: dict[str, float],
    benchmark_buy_hold: dict[str, float],
) -> dict[str, float | bool]:
    """Compare strategy performance against stock and benchmark buy-and-hold."""
    strategy_minus_stock = (
        strategy["total_return"] - stock_buy_hold["total_return"]
    )
    strategy_minus_benchmark = (
        strategy["total_return"] - benchmark_buy_hold["total_return"]
    )
    return {
        "strategy_minus_stock_return": strategy_minus_stock,
        "strategy_minus_benchmark_return": strategy_minus_benchmark,
        "strategy_beats_stock_return": strategy_minus_stock > 0,
        "strategy_beats_benchmark_return": strategy_minus_benchmark > 0,
        "strategy_minus_stock_sharpe": (
            strategy["sharpe_ratio"] - stock_buy_hold["sharpe_ratio"]
        ),
        "strategy_minus_benchmark_sharpe": (
            strategy["sharpe_ratio"] - benchmark_buy_hold["sharpe_ratio"]
        ),
        "strategy_has_lower_drawdown_than_stock": (
            strategy["max_drawdown"] > stock_buy_hold["max_drawdown"]
        ),
        "strategy_has_lower_drawdown_than_benchmark": (
            strategy["max_drawdown"] > benchmark_buy_hold["max_drawdown"]
        ),
    }


def build_summary_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Create compact per-model rows from a full backtest report."""
    return [
        {
            "model": model_name,
            "strategy_beats_stock_return": model_report["comparisons"][
                "strategy_beats_stock_return"
            ],
            "strategy_beats_benchmark_return": model_report["comparisons"][
                "strategy_beats_benchmark_return"
            ],
            "strategy_total_return": model_report["strategy"]["total_return"],
            "strategy_annualized_return": model_report["strategy"][
                "annualized_return"
            ],
            "strategy_sharpe_ratio": model_report["strategy"]["sharpe_ratio"],
            "strategy_max_drawdown": model_report["strategy"]["max_drawdown"],
            "strategy_win_rate": model_report["strategy"]["win_rate"],
            "stock_buy_hold_total_return": model_report["stock_buy_hold"][
                "total_return"
            ],
            "benchmark_buy_hold_total_return": model_report["benchmark_buy_hold"][
                "total_return"
            ],
            "strategy_minus_stock_return": model_report["comparisons"][
                "strategy_minus_stock_return"
            ],
            "strategy_minus_benchmark_return": model_report["comparisons"][
                "strategy_minus_benchmark_return"
            ],
            "strategy_minus_stock_sharpe": model_report["comparisons"][
                "strategy_minus_stock_sharpe"
            ],
            "strategy_minus_benchmark_sharpe": model_report["comparisons"][
                "strategy_minus_benchmark_sharpe"
            ],
            "strategy_has_lower_drawdown_than_stock": model_report["comparisons"][
                "strategy_has_lower_drawdown_than_stock"
            ],
            "strategy_has_lower_drawdown_than_benchmark": model_report["comparisons"][
                "strategy_has_lower_drawdown_than_benchmark"
            ],
            "trades": model_report["trades"],
            "stock_allocations": model_report["stock_allocations"],
            "fallback_allocations": model_report["fallback_allocations"],
            "allocation_changes": model_report["allocation_changes"],
            "total_transaction_cost": model_report["total_transaction_cost"],
        }
        for model_name, model_report in report["models"].items()
    ]


def plot_equity_curves(
    model_trade_logs: dict[str, pd.DataFrame],
    output_path: Path,
    ticker: str,
    benchmark: str,
) -> None:
    """Save comparison charts for returns and drawdowns."""
    first_trade_log = next(iter(model_trade_logs.values()))

    figure, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(11, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )
    returns_axis, drawdown_axis = axes

    returns_axis.plot(
        first_trade_log["Date"],
        first_trade_log["stock_cumulative_return"],
        label=f"Buy and hold {ticker}",
        linewidth=2,
        linestyle="--",
    )
    returns_axis.plot(
        first_trade_log["Date"],
        first_trade_log["benchmark_cumulative_return"],
        label=f"Buy and hold {benchmark}",
        linewidth=2,
        linestyle="--",
    )

    for model_name, trade_log in model_trade_logs.items():
        returns_axis.plot(
            trade_log["Date"],
            trade_log["strategy_cumulative_return"],
            label=f"{model_name} strategy",
            linewidth=2,
        )
        drawdown_axis.plot(
            trade_log["Date"],
            trade_log["strategy_drawdown"],
            label=f"{model_name} strategy",
            linewidth=2,
        )

    drawdown_axis.plot(
        first_trade_log["Date"],
        first_trade_log["stock_drawdown"],
        label=f"Buy and hold {ticker}",
        linewidth=2,
        linestyle="--",
    )
    drawdown_axis.plot(
        first_trade_log["Date"],
        first_trade_log["benchmark_drawdown"],
        label=f"Buy and hold {benchmark}",
        linewidth=2,
        linestyle="--",
    )

    returns_axis.set_title(f"{ticker} Signal Backtest vs {benchmark}")
    returns_axis.set_ylabel("Cumulative return")
    returns_axis.legend()
    returns_axis.grid(True, alpha=0.3)
    drawdown_axis.set_xlabel("Date")
    drawdown_axis.set_ylabel("Drawdown")
    drawdown_axis.legend()
    drawdown_axis.grid(True, alpha=0.3)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def backtest_baselines(
    ticker: str,
    benchmark: str = "SPY",
    horizon: int = 5,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    test_size: float = 0.2,
    rebalance_every: int | None = None,
    fallback_asset: str = "benchmark",
    transaction_cost_bps: float = 0.0,
    confidence_threshold: float = 0.5,
) -> tuple[Path, Path]:
    """Train baseline models and backtest their held-out-period signals."""
    ticker = normalize_ticker(ticker)
    benchmark = normalize_ticker(benchmark)
    rebalance_every = rebalance_every or horizon
    validate_confidence_threshold(confidence_threshold)

    feature_path = find_feature_file(processed_dir, ticker, benchmark, horizon)
    data, target_column = load_feature_dataset(feature_path, horizon)
    x_train, x_test, y_train, y_test = split_by_time(data, target_column, test_size)
    test_data = data.loc[x_test.index].copy()

    report: dict[str, Any] = {
        "ticker": ticker,
        "benchmark": benchmark,
        "horizon": horizon,
        "rebalance_every": rebalance_every,
        "fallback_asset": fallback_asset,
        "transaction_cost_bps": transaction_cost_bps,
        "confidence_threshold": confidence_threshold,
        "feature_file": str(feature_path),
        "rows": int(len(data)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "test_start": str(test_data["Date"].iloc[0].date()),
        "test_end": str(test_data["Date"].iloc[-1].date()),
        "note": (
            "This is an educational backtest over the held-out test period. "
            "It ignores taxes, slippage, and position sizing. Transaction costs "
            "are approximate and are charged when the selected allocation changes."
        ),
        "models": {},
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    model_trade_logs: dict[str, pd.DataFrame] = {}

    for model_name, model in build_models().items():
        model.fit(x_train[FEATURE_COLUMNS], y_train)
        predictions = model.predict(x_test[FEATURE_COLUMNS])
        probabilities = predict_probabilities(model, x_test[FEATURE_COLUMNS])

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
        model_trade_logs[model_name] = trade_log

        report["models"][model_name] = summarize_model_backtest(
            model=model,
            x_test=x_test[FEATURE_COLUMNS],
            y_test=y_test,
            trade_log=trade_log,
            model_name=model_name,
            ticker=ticker,
            benchmark=benchmark,
            horizon=horizon,
            reports_dir=reports_dir,
            rebalance_every=rebalance_every,
            fallback_asset=fallback_asset,
            predictions=predictions,
            probabilities=probabilities,
            confidence_threshold=confidence_threshold,
        )

    summary_path = reports_dir / f"{ticker}_backtest_summary_vs_{benchmark}_{horizon}d.csv"
    pd.DataFrame(build_summary_rows(report)).to_csv(summary_path, index=False)

    figure_path = reports_dir / "figures" / f"{ticker}_backtest_vs_{benchmark}_{horizon}d.png"
    plot_equity_curves(
        model_trade_logs=model_trade_logs,
        output_path=figure_path,
        ticker=ticker,
        benchmark=benchmark,
    )

    report_path = reports_dir / f"{ticker}_backtest_vs_{benchmark}_{horizon}d.json"
    report["summary_csv"] = str(summary_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report_path, figure_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backtest baseline stock outperformance signals."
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
        help=(
            "Minimum predicted outperformance probability required to hold the "
            "stock when probabilities are available. Default: 0.5."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report_path, figure_path = backtest_baselines(
        ticker=args.ticker,
        benchmark=args.benchmark,
        horizon=args.horizon,
        processed_dir=args.processed_dir,
        reports_dir=args.reports_dir,
        test_size=args.test_size,
        rebalance_every=args.rebalance_every,
        fallback_asset=args.fallback_asset,
        transaction_cost_bps=args.transaction_cost_bps,
        confidence_threshold=args.confidence_threshold,
    )
    print(f"Saved backtest report -> {report_path}")
    print(f"Saved equity curve -> {figure_path}")


if __name__ == "__main__":
    main()
