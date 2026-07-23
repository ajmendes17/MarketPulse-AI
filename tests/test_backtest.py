import pandas as pd

from marketpulse_ai.evaluation.backtest import (
    build_trade_log,
    calculate_turnover_costs,
    compare_to_buy_hold,
    max_drawdown,
    summarize_return_series,
)


def test_summarize_return_series() -> None:
    summary = summarize_return_series(
        pd.Series([0.10, -0.05, 0.02]),
        trading_days_per_period=5,
    )

    assert round(summary["total_return"], 6) == 0.0659
    assert round(summary["win_rate"], 6) == 0.666667
    assert summary["best_period"] == 0.10
    assert summary["worst_period"] == -0.05


def test_max_drawdown() -> None:
    cumulative_return = pd.Series([0.10, 0.20, 0.08, 0.25])

    assert round(max_drawdown(cumulative_return), 6) == -0.10


def test_calculate_turnover_costs() -> None:
    selected_assets = pd.Series(["stock", "stock", "benchmark", "stock"])
    costs = calculate_turnover_costs(selected_assets, transaction_cost_bps=5)

    assert costs.tolist() == [0.0005, 0.0, 0.0005, 0.0005]


def test_build_trade_log_uses_cash_fallback_and_costs() -> None:
    test_data = pd.DataFrame(
        {
            "Date": pd.date_range("2026-01-01", periods=4),
            "forward_return_5d": [0.10, 0.02, -0.01, 0.04],
            "benchmark_forward_return_5d": [0.01, 0.01, 0.02, 0.01],
        }
    )

    trade_log = build_trade_log(
        test_data=test_data,
        predictions=pd.Series([1, 0, 1, 0]).to_numpy(),
        probabilities=None,
        horizon=5,
        rebalance_every=1,
        fallback_asset="cash",
        transaction_cost_bps=5,
    )

    assert trade_log["selected_asset"].tolist() == ["stock", "cash", "stock", "cash"]
    assert trade_log["strategy_gross_return"].tolist() == [0.10, 0.0, -0.01, 0.0]
    assert trade_log["transaction_cost"].tolist() == [0.0005, 0.0005, 0.0005, 0.0005]


def test_build_trade_log_uses_confidence_threshold() -> None:
    test_data = pd.DataFrame(
        {
            "Date": pd.date_range("2026-01-01", periods=4),
            "forward_return_5d": [0.10, 0.02, -0.01, 0.04],
            "benchmark_forward_return_5d": [0.01, 0.01, 0.02, 0.01],
        }
    )

    trade_log = build_trade_log(
        test_data=test_data,
        predictions=pd.Series([1, 1, 1, 1]).to_numpy(),
        probabilities=pd.Series([0.70, 0.59, 0.61, 0.40]).to_numpy(),
        horizon=5,
        rebalance_every=1,
        fallback_asset="benchmark",
        transaction_cost_bps=0,
        confidence_threshold=0.60,
    )

    assert trade_log["prediction"].tolist() == [1, 0, 1, 0]
    assert trade_log["selected_asset"].tolist() == [
        "stock",
        "benchmark",
        "stock",
        "benchmark",
    ]
    assert trade_log["strategy_gross_return"].tolist() == [0.10, 0.01, -0.01, 0.01]


def test_compare_to_buy_hold_flags_stock_and_benchmark_gaps() -> None:
    comparison = compare_to_buy_hold(
        strategy={
            "total_return": 0.20,
            "sharpe_ratio": 1.5,
            "max_drawdown": -0.05,
        },
        stock_buy_hold={
            "total_return": 0.30,
            "sharpe_ratio": 1.2,
            "max_drawdown": -0.10,
        },
        benchmark_buy_hold={
            "total_return": 0.10,
            "sharpe_ratio": 1.7,
            "max_drawdown": -0.03,
        },
    )

    assert round(comparison["strategy_minus_stock_return"], 6) == -0.10
    assert round(comparison["strategy_minus_benchmark_return"], 6) == 0.10
    assert comparison["strategy_beats_stock_return"] is False
    assert comparison["strategy_beats_benchmark_return"] is True
    assert comparison["strategy_has_lower_drawdown_than_stock"] is True
    assert comparison["strategy_has_lower_drawdown_than_benchmark"] is False
