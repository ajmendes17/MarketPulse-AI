"""Streamlit dashboard entry point."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORTS_DIR = PROJECT_ROOT / "reports"
BATCH_RESULTS_PATH = REPORTS_DIR / "batch_results_vs_SPY_5d.csv"
STOCK_COMPARISON_PATH = REPORTS_DIR / "batch_stock_comparison_vs_SPY_5d.csv"
NEURAL_BACKTEST_PATH = REPORTS_DIR / "batch_neural_net_results_vs_SPY_5d.csv"
THRESHOLD_SWEEP_PATH = REPORTS_DIR / "neural_threshold_sweep_vs_SPY_5d.csv"
PERCENT_COLUMNS = [
    "strategy_total_return",
    "stock_buy_hold_total_return",
    "benchmark_buy_hold_total_return",
    "strategy_minus_stock",
    "strategy_minus_benchmark",
    "strategy_max_drawdown",
    "stock_buy_hold_max_drawdown",
    "benchmark_buy_hold_max_drawdown",
    "strategy_win_rate",
]
NEURAL_BACKTEST_PERCENT_COLUMNS = [
    "confidence_threshold",
    "strategy_total_return",
    "stock_buy_hold_total_return",
    "benchmark_buy_hold_total_return",
    "strategy_minus_stock",
    "strategy_minus_benchmark",
    "strategy_max_drawdown",
    "strategy_win_rate",
    "classification_precision",
    "classification_recall",
    "classification_f1",
    "classification_roc_auc",
]
THRESHOLD_SWEEP_PERCENT_COLUMNS = [
    *NEURAL_BACKTEST_PERCENT_COLUMNS,
    "strategy_annualized_return",
]
SIGNED_PERCENT_COLUMNS = [
    "strategy_minus_stock",
    "strategy_minus_benchmark",
]
MODEL_METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
MODEL_LABELS = {
    "dense_neural_net": "Neural Net",
    "logistic_regression": "Logistic",
    "random_forest": "Random Forest",
}
MODEL_COLORS = {
    "dense_neural_net": "#4f8cff",
    "logistic_regression": "#31c48d",
    "random_forest": "#f59e0b",
}
MODEL_ORDER = ["dense_neural_net", "logistic_regression", "random_forest"]
POSITIVE_COLOR = "#31c48d"
NEGATIVE_COLOR = "#f05252"


def inject_styles() -> None:
    """Add small dashboard-specific styles."""
    st.markdown(
        """
        <style>
        .signed-positive {
            color: #31c48d;
            font-weight: 700;
        }
        .signed-negative {
            color: #f05252;
            font-weight: 700;
        }
        .colored-metric-label {
            color: rgba(250, 250, 250, 0.78);
            font-size: 1rem;
            font-weight: 600;
            margin-bottom: 0.2rem;
        }
        .colored-metric-value {
            font-size: 2.75rem;
            line-height: 1.1;
            font-weight: 400;
            letter-spacing: 0;
            margin: 0 0 0.65rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    """Load a report CSV from disk."""
    return pd.read_csv(path)


@st.cache_data
def load_model_metric_reports(
    reports_dir: Path,
    benchmark: str = "SPY",
    horizon: int = 5,
) -> pd.DataFrame:
    """Load baseline and neural-network classification metric reports."""
    rows: list[dict[str, object]] = []
    baseline_pattern = f"*_baseline_vs_{benchmark}_{horizon}d.json"
    neural_pattern = f"*_neural_net_vs_{benchmark}_{horizon}d.json"

    for path in sorted(reports_dir.glob(baseline_pattern)):
        report = json.loads(path.read_text(encoding="utf-8"))
        for model_name, metrics in report["models"].items():
            rows.append(
                {
                    "ticker": report["ticker"],
                    "model": model_name,
                    "backend": "sklearn",
                    "test_start": report["test_start"],
                    "test_end": report["test_end"],
                    "test_rows": report["test_rows"],
                    "accuracy": metrics.get("accuracy"),
                    "precision": metrics.get("precision"),
                    "recall": metrics.get("recall"),
                    "f1": metrics.get("f1"),
                    "roc_auc": metrics.get("roc_auc"),
                }
            )

    for path in sorted(reports_dir.glob(neural_pattern)):
        report = json.loads(path.read_text(encoding="utf-8"))
        metrics = report["metrics"]
        rows.append(
            {
                "ticker": report["ticker"],
                "model": "dense_neural_net",
                "backend": report.get("backend", "unknown"),
                "test_start": report["test_start"],
                "test_end": report["test_end"],
                "test_rows": report["test_rows"],
                "accuracy": metrics.get("accuracy"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1": metrics.get("f1"),
                "roc_auc": metrics.get("roc_auc"),
            }
        )

    return pd.DataFrame(rows)


def format_percent(value: float) -> str:
    return f"{value:.1%}"


def format_number(value: float) -> str:
    return f"{value:.2f}"


def display_model_name(model_name: str) -> str:
    """Return a dashboard-friendly model name."""
    return MODEL_LABELS.get(model_name, model_name.replace("_", " ").title())


def display_signed_metric(
    container: st.delta_generator.DeltaGenerator,
    label: str,
    value: float,
) -> None:
    """Display a large metric value with positive/negative color."""
    css_class = "signed-positive" if value >= 0 else "signed-negative"
    with container:
        st.markdown(
            f"""
            <div class="colored-metric-label">{label}</div>
            <div class="colored-metric-value {css_class}">{value:+.1%}</div>
            """,
            unsafe_allow_html=True,
        )


def make_hit_rate_figure(count: int, total: int, color: str) -> go.Figure:
    """Build a compact donut chart for hit-rate style metrics."""
    misses = max(total - count, 0)
    percent = count / total if total else 0
    figure = go.Figure(
        data=[
            go.Pie(
                values=[count, misses],
                hole=0.72,
                sort=False,
                direction="clockwise",
                marker={"colors": [color, "#2b3038"]},
                textinfo="none",
                hoverinfo="skip",
            )
        ]
    )
    figure.update_layout(
        height=176,
        margin={"l": 0, "r": 0, "t": 12, "b": 0},
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        annotations=[
            {
                "text": f"<b>{count}/{total}</b><br><span style='font-size:15px'>{percent:.0%}</span>",
                "x": 0.5,
                "y": 0.5,
                "font": {"size": 24, "color": "white"},
                "showarrow": False,
            }
        ],
    )
    return figure


def display_hit_rate_card(
    container: st.delta_generator.DeltaGenerator,
    label: str,
    count: int,
    total: int,
    color: str,
) -> None:
    """Display a donut gauge for a hit-rate metric."""
    rate = count / total if total else 0
    with container:
        st.markdown(f"**{label}**")
        st.plotly_chart(
            make_hit_rate_figure(count, total, color),
            width="stretch",
            config={"displayModeBar": False},
        )
        st.caption(f"{count}/{total} strategies ({rate:.0%})")


def show_missing_reports() -> None:
    st.warning("Batch reports were not found.")
    st.code(
        "PYTHONPATH=src python -m marketpulse_ai.pipeline.run_batch "
        "--benchmark SPY --horizon 5 --transaction-cost-bps 5",
        language="bash",
    )


def filter_results(data: pd.DataFrame) -> pd.DataFrame:
    """Apply sidebar filters."""
    tickers = sorted(data["ticker"].unique())
    models = sorted(data["model"].unique())

    ticker_scope = st.sidebar.selectbox("Tickers", ["All", "Choose tickers"])
    if ticker_scope == "All":
        selected_tickers = tickers
        st.sidebar.caption(f"Showing all {len(tickers)} tickers")
    else:
        selected_tickers = st.sidebar.multiselect(
            "Choose tickers",
            tickers,
            default=tickers[: min(3, len(tickers))],
        )

    model_scope = st.sidebar.selectbox("Models", ["All", "Choose models"])
    if model_scope == "All":
        selected_models = models
        st.sidebar.caption(f"Showing all {len(models)} models")
    else:
        selected_models = st.sidebar.multiselect(
            "Choose models",
            models,
            default=models,
        )

    beat_filter = st.sidebar.selectbox(
        "Return comparison",
        ["All", "Beat SPY", "Beat stock", "Beat both"],
    )

    filtered = data[
        data["ticker"].isin(selected_tickers) & data["model"].isin(selected_models)
    ].copy()

    if beat_filter == "Beat SPY":
        filtered = filtered[filtered["strategy_beats_benchmark_return"]]
    elif beat_filter == "Beat stock":
        filtered = filtered[filtered["strategy_beats_stock_return"]]
    elif beat_filter == "Beat both":
        filtered = filtered[
            filtered["strategy_beats_benchmark_return"]
            & filtered["strategy_beats_stock_return"]
        ]

    return filtered


def display_metric_row(data: pd.DataFrame) -> None:
    """Display high-level batch metrics."""
    total_rows = len(data)
    beat_stock = int(data["strategy_beats_stock_return"].sum())
    beat_benchmark = int(data["strategy_beats_benchmark_return"].sum())
    best_row = data.sort_values("strategy_total_return", ascending=False).iloc[0]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Strategies", total_rows)
    display_hit_rate_card(col2, "Beat Stock", beat_stock, total_rows, "#4f8cff")
    display_hit_rate_card(col3, "Beat SPY", beat_benchmark, total_rows, "#31c48d")
    col4.metric(
        "Best Return",
        format_percent(best_row["strategy_total_return"]),
        f"{best_row['ticker']} {best_row['model']}",
    )


def style_signed_percent_columns(table: pd.DataFrame) -> pd.io.formats.style.Styler:
    """Color return-difference columns green/red in dataframes."""
    signed_columns = [
        column for column in SIGNED_PERCENT_COLUMNS if column in table.columns
    ]

    def color_signed_values(value: str) -> str:
        numeric_value = float(value.replace("%", ""))
        color = POSITIVE_COLOR if numeric_value >= 0 else NEGATIVE_COLOR
        return f"color: {color}; font-weight: 700;"

    return table.style.map(color_signed_values, subset=signed_columns)


def format_table_values(table: pd.DataFrame) -> pd.DataFrame:
    """Format display-only dataframe values."""
    formatted = table.copy()
    for column in PERCENT_COLUMNS:
        if column in formatted.columns:
            formatted[column] = formatted[column].map(lambda value: f"{value:.1%}")
    if "strategy_sharpe_ratio" in formatted.columns:
        formatted["strategy_sharpe_ratio"] = formatted["strategy_sharpe_ratio"].map(
            lambda value: f"{value:.2f}"
        )
    return formatted


def format_model_metric_table(table: pd.DataFrame) -> pd.DataFrame:
    """Format model classification metrics for display."""
    formatted = table.copy()
    if "model" in formatted.columns:
        formatted["model"] = formatted["model"].map(display_model_name)
    for column in MODEL_METRIC_COLUMNS:
        if column in formatted.columns:
            formatted[column] = formatted[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.1%}"
            )
    return formatted


def format_neural_backtest_table(table: pd.DataFrame) -> pd.DataFrame:
    """Format neural-net strategy metrics for display."""
    formatted = table.copy()
    for column in NEURAL_BACKTEST_PERCENT_COLUMNS:
        if column in formatted.columns:
            formatted[column] = formatted[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.1%}"
            )
    if "strategy_sharpe_ratio" in formatted.columns:
        formatted["strategy_sharpe_ratio"] = formatted["strategy_sharpe_ratio"].map(
            lambda value: "" if pd.isna(value) else f"{value:.2f}"
        )
    return formatted


def format_threshold_sweep_table(table: pd.DataFrame) -> pd.DataFrame:
    """Format threshold sweep rows for display."""
    formatted = table.copy()
    for column in THRESHOLD_SWEEP_PERCENT_COLUMNS:
        if column in formatted.columns:
            formatted[column] = formatted[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.1%}"
            )
    if "strategy_sharpe_ratio" in formatted.columns:
        formatted["strategy_sharpe_ratio"] = formatted["strategy_sharpe_ratio"].map(
            lambda value: "" if pd.isna(value) else f"{value:.2f}"
        )
    return formatted


def display_table(data: pd.DataFrame, title: str) -> None:
    """Render a compact sortable table."""
    columns = [
        "ticker",
        "model",
        "strategy_total_return",
        "stock_buy_hold_total_return",
        "benchmark_buy_hold_total_return",
        "strategy_minus_stock",
        "strategy_minus_benchmark",
        "strategy_sharpe_ratio",
        "strategy_max_drawdown",
        "strategy_beats_stock_return",
        "strategy_beats_benchmark_return",
    ]
    table = data[columns].copy()

    st.subheader(title)
    st.dataframe(
        style_signed_percent_columns(format_table_values(table)),
        width="stretch",
    )


def display_detail(data: pd.DataFrame) -> None:
    """Show detailed view for one ticker/model pair."""
    st.subheader("Strategy Detail")
    options = [
        f"{row.ticker} | {row.model}"
        for row in data.sort_values(["ticker", "model"]).itertuples()
    ]
    selected = st.selectbox("Select strategy", options)
    ticker, model = selected.split(" | ")
    row = data[(data["ticker"] == ticker) & (data["model"] == model)].iloc[0]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Strategy", format_percent(row["strategy_total_return"]))
    col2.metric("Stock", format_percent(row["stock_buy_hold_total_return"]))
    col3.metric("SPY", format_percent(row["benchmark_buy_hold_total_return"]))
    col4.metric("Sharpe", format_number(row["strategy_sharpe_ratio"]))

    col5, col6, col7, col8 = st.columns(4)
    display_signed_metric(col5, "Vs Stock", row["strategy_minus_stock"])
    display_signed_metric(col6, "Vs SPY", row["strategy_minus_benchmark"])
    col7.metric("Max Drawdown", format_percent(row["strategy_max_drawdown"]))
    col8.metric("Win Rate", format_percent(row["strategy_win_rate"]))

    figure_path = Path(row["figure"])
    if figure_path.exists():
        st.image(str(figure_path), width="stretch")
    else:
        st.info("Equity curve image not found for this strategy.")

    trade_log_path = Path(row["trade_log"])
    if trade_log_path.exists():
        trade_log = load_csv(trade_log_path)
        st.subheader("Trade Log")
        st.dataframe(trade_log, width="stretch")


def make_model_metric_figure(data: pd.DataFrame, metric: str) -> go.Figure:
    """Build a grouped bar chart for model metrics by ticker."""
    plot_data = data.dropna(subset=[metric]).copy()
    tickers = sorted(plot_data["ticker"].unique())
    figure = go.Figure()

    for model_name in MODEL_ORDER:
        model_data = (
            plot_data[plot_data["model"] == model_name]
            .set_index("ticker")
            .reindex(tickers)
        )
        if model_data[metric].isna().all():
            continue

        figure.add_trace(
            go.Bar(
                name=display_model_name(model_name),
                x=tickers,
                y=model_data[metric],
                marker={"color": MODEL_COLORS.get(model_name, "#94a3b8")},
                text=[
                    "" if pd.isna(value) else f"{value:.0%}"
                    for value in model_data[metric]
                ],
                textposition="outside",
                hovertemplate=(
                    "%{x}<br>"
                    f"{display_model_name(model_name)}<br>"
                    "%{y:.1%}<extra></extra>"
                ),
            )
        )

    max_value = plot_data[metric].max()
    figure.update_layout(
        barmode="group",
        height=420,
        margin={"l": 0, "r": 16, "t": 8, "b": 0},
        yaxis={"tickformat": ".0%", "range": [0, min(1.0, max_value + 0.12)]},
        xaxis={"title": ""},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return figure


def make_neural_strategy_figure(data: pd.DataFrame, metric: str) -> go.Figure:
    """Build a neural-net strategy bar chart."""
    plot_data = data.dropna(subset=[metric]).sort_values(metric, ascending=False)
    colors = [
        POSITIVE_COLOR if value >= 0 else NEGATIVE_COLOR
        for value in plot_data[metric]
    ]
    figure = go.Figure(
        data=[
            go.Bar(
                x=plot_data["ticker"],
                y=plot_data[metric],
                marker={"color": colors},
                text=[f"{value:.0%}" for value in plot_data[metric]],
                textposition="outside",
                hovertemplate="%{x}<br>%{y:.1%}<extra></extra>",
            )
        ]
    )
    y_min = min(0, float(plot_data[metric].min()) - 0.08)
    y_max = max(0, float(plot_data[metric].max()) + 0.12)
    figure.update_layout(
        height=360,
        margin={"l": 0, "r": 16, "t": 8, "b": 0},
        yaxis={"tickformat": ".0%", "range": [y_min, y_max]},
        xaxis={"title": ""},
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return figure


def make_threshold_sweep_figure(data: pd.DataFrame, metric: str) -> go.Figure:
    """Build a line chart for threshold sweep results."""
    figure = go.Figure()
    for ticker, ticker_data in data.sort_values("confidence_threshold").groupby("ticker"):
        figure.add_trace(
            go.Scatter(
                x=ticker_data["confidence_threshold"],
                y=ticker_data[metric],
                mode="lines+markers",
                name=ticker,
                hovertemplate="%{fullData.name}<br>%{x:.0%}<br>%{y:.1%}<extra></extra>",
            )
        )

    figure.update_layout(
        height=420,
        margin={"l": 0, "r": 16, "t": 8, "b": 0},
        xaxis={"tickformat": ".0%", "title": "Confidence threshold"},
        yaxis={"tickformat": ".0%"},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return figure


def make_training_history_figure(history: pd.DataFrame) -> go.Figure:
    """Build a learning-history chart."""
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=history["epoch"],
            y=history["loss"],
            mode="lines",
            name="Training Loss",
            line={"color": "#4f8cff"},
        )
    )
    if "validation_loss" in history.columns and history["validation_loss"].notna().any():
        figure.add_trace(
            go.Scatter(
                x=history["epoch"],
                y=history["validation_loss"],
                mode="lines",
                name="Validation Loss",
                line={"color": "#f59e0b"},
            )
        )
    figure.update_layout(
        height=320,
        margin={"l": 0, "r": 16, "t": 8, "b": 0},
        xaxis={"title": "Epoch"},
        yaxis={"title": "Loss"},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return figure


def display_neural_strategy_section(neural_backtests: pd.DataFrame) -> None:
    """Show neural-net backtest performance."""
    st.subheader("Neural-Net Strategy Backtest")
    if neural_backtests.empty:
        st.info("No combined neural-net backtest report found yet.")
        st.code(
            "PYTHONPATH=src python -m marketpulse_ai.pipeline.run_batch "
            "--benchmark SPY --horizon 5 --transaction-cost-bps 5 --include-neural",
            language="bash",
        )
        return

    best_row = neural_backtests.sort_values(
        "strategy_total_return", ascending=False
    ).iloc[0]
    beat_stock = int(neural_backtests["strategy_beats_stock_return"].sum())
    beat_spy = int(neural_backtests["strategy_beats_benchmark_return"].sum())
    total = len(neural_backtests)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Neural Strategies", total)
    col2.metric("Beat Stock", f"{beat_stock}/{total}")
    col3.metric("Beat SPY", f"{beat_spy}/{total}")
    col4.metric(
        "Best Return",
        format_percent(best_row["strategy_total_return"]),
        best_row["ticker"],
    )

    strategy_metric = st.selectbox(
        "Rank neural backtests by",
        ["strategy_total_return", "strategy_minus_stock", "strategy_minus_benchmark"],
        format_func=lambda value: value.replace("_", " ").title(),
    )
    st.plotly_chart(
        make_neural_strategy_figure(neural_backtests, strategy_metric),
        width="stretch",
        config={"displayModeBar": False},
    )

    columns = [
        "ticker",
        "confidence_threshold",
        "strategy_total_return",
        "stock_buy_hold_total_return",
        "benchmark_buy_hold_total_return",
        "strategy_minus_stock",
        "strategy_minus_benchmark",
        "strategy_sharpe_ratio",
        "strategy_max_drawdown",
        "stock_allocations",
        "classification_precision",
        "classification_recall",
        "classification_roc_auc",
    ]
    table = format_neural_backtest_table(neural_backtests[columns])
    table = table.rename(
        columns={
            "ticker": "Ticker",
            "confidence_threshold": "Threshold",
            "strategy_total_return": "Strategy",
            "stock_buy_hold_total_return": "Stock Hold",
            "benchmark_buy_hold_total_return": "SPY Hold",
            "strategy_minus_stock": "Vs Stock",
            "strategy_minus_benchmark": "Vs SPY",
            "strategy_sharpe_ratio": "Sharpe",
            "strategy_max_drawdown": "Max Drawdown",
            "stock_allocations": "Stock Trades",
            "classification_precision": "Precision",
            "classification_recall": "Recall",
            "classification_roc_auc": "ROC AUC",
        }
    )
    st.dataframe(table, width="stretch", hide_index=True)


def display_threshold_sweep_section(threshold_sweep: pd.DataFrame) -> None:
    """Show neural-net confidence threshold sweep results."""
    st.subheader("Confidence Threshold Sweep")
    if threshold_sweep.empty:
        st.info("No threshold sweep report found yet.")
        st.code(
            "PYTHONPATH=src python -m marketpulse_ai.evaluation.sweep_neural_thresholds "
            "--benchmark SPY --horizon 5 --transaction-cost-bps 5",
            language="bash",
        )
        return

    best_rows = threshold_sweep.sort_values(
        ["ticker", "strategy_total_return"], ascending=[True, False]
    ).drop_duplicates("ticker")
    best_overall = best_rows.sort_values("strategy_total_return", ascending=False).iloc[0]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Sweep Runs", len(threshold_sweep))
    col2.metric("Tickers", threshold_sweep["ticker"].nunique())
    col3.metric("Best Threshold", format_percent(best_overall["confidence_threshold"]))
    col4.metric(
        "Best Sweep Return",
        format_percent(best_overall["strategy_total_return"]),
        best_overall["ticker"],
    )

    sweep_metric = st.selectbox(
        "Rank thresholds by",
        ["strategy_total_return", "strategy_minus_stock", "strategy_minus_benchmark"],
        format_func=lambda value: value.replace("_", " ").title(),
    )
    st.plotly_chart(
        make_threshold_sweep_figure(threshold_sweep, sweep_metric),
        width="stretch",
        config={"displayModeBar": False},
    )

    columns = [
        "ticker",
        "confidence_threshold",
        "strategy_total_return",
        "stock_buy_hold_total_return",
        "benchmark_buy_hold_total_return",
        "strategy_minus_stock",
        "strategy_minus_benchmark",
        "strategy_sharpe_ratio",
        "strategy_max_drawdown",
        "stock_allocations",
        "classification_precision",
        "classification_recall",
        "classification_roc_auc",
    ]
    table = format_threshold_sweep_table(best_rows[columns])
    table = table.rename(
        columns={
            "ticker": "Ticker",
            "confidence_threshold": "Best Threshold",
            "strategy_total_return": "Strategy",
            "stock_buy_hold_total_return": "Stock Hold",
            "benchmark_buy_hold_total_return": "SPY Hold",
            "strategy_minus_stock": "Vs Stock",
            "strategy_minus_benchmark": "Vs SPY",
            "strategy_sharpe_ratio": "Sharpe",
            "strategy_max_drawdown": "Max Drawdown",
            "stock_allocations": "Stock Trades",
            "classification_precision": "Precision",
            "classification_recall": "Recall",
            "classification_roc_auc": "ROC AUC",
        }
    )
    st.dataframe(table, width="stretch", hide_index=True)

    history_options = [
        f"{row.ticker} @ {row.confidence_threshold:.0%}"
        for row in best_rows.sort_values("ticker").itertuples()
        if isinstance(row.training_history_csv, str) and Path(row.training_history_csv).exists()
    ]
    if history_options:
        selected_history = st.selectbox("Training history", history_options)
        selected_ticker, selected_threshold = selected_history.split(" @ ")
        threshold_value = float(selected_threshold.strip("%")) / 100
        selected_row = best_rows[
            (best_rows["ticker"] == selected_ticker)
            & (best_rows["confidence_threshold"].round(4) == round(threshold_value, 4))
        ].iloc[0]
        history = load_csv(Path(selected_row["training_history_csv"]))
        st.plotly_chart(
            make_training_history_figure(history),
            width="stretch",
            config={"displayModeBar": False},
        )


def display_neural_network_tab(
    model_metrics: pd.DataFrame,
    neural_backtests: pd.DataFrame,
    threshold_sweep: pd.DataFrame,
) -> None:
    """Show neural-network classification results against baseline models."""
    st.subheader("Neural Network Classifier")
    if model_metrics.empty:
        st.info("No neural network reports found yet.")
        st.code(
            "PYTHONPATH=src python -m marketpulse_ai.models.train_neural_net "
            "AAPL --benchmark SPY --horizon 5",
            language="bash",
        )
        return

    neural_rows = model_metrics[model_metrics["model"] == "dense_neural_net"].copy()
    if neural_rows.empty:
        st.info("Baseline reports are available, but neural network reports are not yet.")
        return

    best_auc = neural_rows.sort_values("roc_auc", ascending=False).iloc[0]
    average_auc = neural_rows["roc_auc"].mean()
    best_precision = neural_rows.sort_values("precision", ascending=False).iloc[0]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Neural Runs", len(neural_rows))
    col2.metric("Avg ROC AUC", format_percent(average_auc))
    col3.metric(
        "Best ROC AUC",
        format_percent(best_auc["roc_auc"]),
        f"{best_auc['ticker']}",
    )
    col4.metric(
        "Best Precision",
        format_percent(best_precision["precision"]),
        f"{best_precision['ticker']}",
    )

    st.caption(
        "Classifier metrics only. These neural-net signals are not included in "
        "the backtest leaderboard yet."
    )

    selected_metric = st.selectbox(
        "Rank models by",
        ["roc_auc", "precision", "f1", "accuracy", "recall"],
        format_func=lambda value: value.replace("_", " ").title(),
    )
    ranked = model_metrics.sort_values(selected_metric, ascending=False)
    st.plotly_chart(
        make_model_metric_figure(ranked, selected_metric),
        width="stretch",
        config={"displayModeBar": False},
    )

    st.subheader("Model Metric Comparison")
    display_columns = [
        "ticker",
        "model",
        "backend",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "test_rows",
        "test_start",
        "test_end",
    ]
    display_table_data = format_model_metric_table(ranked[display_columns])
    display_table_data = display_table_data.rename(
        columns={
            "ticker": "Ticker",
            "model": "Model",
            "backend": "Backend",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "roc_auc": "ROC AUC",
            "test_rows": "Test Rows",
            "test_start": "Test Start",
            "test_end": "Test End",
        }
    )
    st.dataframe(
        display_table_data,
        width="stretch",
        hide_index=True,
    )

    with st.expander("Neural network architecture"):
        st.write(
            "15 engineered features -> 32 hidden neurons -> "
            "16 hidden neurons -> 1 probability output"
        )
        st.write(
            "The output is the estimated probability that the stock beats SPY "
            "over the next 5 trading days."
        )

    st.divider()
    display_neural_strategy_section(neural_backtests)
    st.divider()
    display_threshold_sweep_section(threshold_sweep)


def main() -> None:
    st.set_page_config(page_title="MarketPulse AI", layout="wide")
    inject_styles()
    st.title("MarketPulse AI")
    st.caption("Stock signal research dashboard")

    if not BATCH_RESULTS_PATH.exists() or not STOCK_COMPARISON_PATH.exists():
        show_missing_reports()
        return

    batch_results = load_csv(BATCH_RESULTS_PATH)
    stock_comparison = load_csv(STOCK_COMPARISON_PATH)
    filtered_results = filter_results(batch_results)
    filtered_stock = stock_comparison[
        stock_comparison["ticker"].isin(filtered_results["ticker"])
        & stock_comparison["model"].isin(filtered_results["model"])
    ]

    if filtered_results.empty:
        st.info("No strategies match the current filters.")
        return

    display_metric_row(filtered_results)

    model_metrics = load_model_metric_reports(REPORTS_DIR)
    neural_backtests = (
        load_csv(NEURAL_BACKTEST_PATH) if NEURAL_BACKTEST_PATH.exists() else pd.DataFrame()
    )
    threshold_sweep = (
        load_csv(THRESHOLD_SWEEP_PATH) if THRESHOLD_SWEEP_PATH.exists() else pd.DataFrame()
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Leaderboard", "Stock Comparison", "Detail", "Neural Network"]
    )
    with tab1:
        display_table(
            filtered_results.sort_values(
                ["strategy_minus_benchmark", "strategy_sharpe_ratio"],
                ascending=[False, False],
            ),
            "Ranked Against SPY",
        )
    with tab2:
        display_table(
            filtered_stock,
            "Ranked Against Stock Buy-And-Hold",
        )
    with tab3:
        display_detail(filtered_results)
    with tab4:
        visible_metrics = model_metrics[
            model_metrics["ticker"].isin(filtered_results["ticker"])
        ]
        if not neural_backtests.empty:
            visible_neural_backtests = neural_backtests[
                neural_backtests["ticker"].isin(filtered_results["ticker"])
            ]
        else:
            visible_neural_backtests = neural_backtests
        if not threshold_sweep.empty:
            visible_threshold_sweep = threshold_sweep[
                threshold_sweep["ticker"].isin(filtered_results["ticker"])
            ]
        else:
            visible_threshold_sweep = threshold_sweep
        display_neural_network_tab(
            visible_metrics,
            visible_neural_backtests,
            visible_threshold_sweep,
        )


if __name__ == "__main__":
    main()
