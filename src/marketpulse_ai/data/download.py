"""Download historical market data with yfinance.

This module stores one CSV per ticker in ``data/raw``. Keeping raw data
separate from processed features makes the ML pipeline easier to debug.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA", "SPY"]


def normalize_ticker(ticker: str) -> str:
    """Normalize ticker symbols for filenames and yfinance calls."""
    return ticker.strip().upper()


def build_output_path(
    output_dir: Path,
    ticker: str,
    period: str | None,
    start: str | None,
    end: str | None,
    interval: str,
) -> Path:
    """Create a descriptive output path for a ticker download."""
    date_label = f"{start or 'auto'}_to_{end or 'latest'}" if start or end else period
    return output_dir / f"{ticker}_{date_label}_{interval}.csv"


def download_ticker(
    ticker: str,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    period: str = "5y",
    start: str | None = None,
    end: str | None = None,
    interval: str = "1d",
    auto_adjust: bool = True,
) -> Path:
    """Download one ticker and save it as a CSV file."""
    import yfinance as yf

    ticker = normalize_ticker(ticker)
    output_dir.mkdir(parents=True, exist_ok=True)

    download_kwargs = {
        "tickers": ticker,
        "interval": interval,
        "auto_adjust": auto_adjust,
        "multi_level_index": False,
        "progress": False,
        "threads": False,
    }

    if start or end:
        download_kwargs["start"] = start
        download_kwargs["end"] = end
        period_for_filename = None
    else:
        download_kwargs["period"] = period
        period_for_filename = period

    data = yf.download(**download_kwargs)
    if data.empty:
        raise ValueError(f"No data returned for ticker {ticker}.")

    data = data.reset_index()
    if getattr(data.columns, "nlevels", 1) > 1:
        data.columns = [
            "_".join(str(part) for part in column if str(part) and str(part) != ticker)
            for column in data.columns
        ]

    first_column = data.columns[0]
    if first_column != "Date":
        data = data.rename(columns={first_column: "Date"})

    output_path = build_output_path(
        output_dir=output_dir,
        ticker=ticker,
        period=period_for_filename,
        start=start,
        end=end,
        interval=interval,
    )
    data.to_csv(output_path, index=False)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download historical stock data from Yahoo Finance."
    )
    parser.add_argument(
        "tickers",
        nargs="*",
        default=DEFAULT_TICKERS,
        help="Ticker symbols to download, such as AAPL MSFT NVDA SPY.",
    )
    parser.add_argument(
        "--period",
        default="5y",
        help="Lookback period when start/end are not supplied, such as 1y, 5y, 10y, max.",
    )
    parser.add_argument(
        "--start",
        help="Optional start date in YYYY-MM-DD format. Overrides --period when supplied.",
    )
    parser.add_argument(
        "--end",
        help="Optional end date in YYYY-MM-DD format. Yahoo treats this as exclusive.",
    )
    parser.add_argument(
        "--interval",
        default="1d",
        help="Data interval, such as 1d, 1wk, 1mo, or intraday intervals like 1h.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where CSV files will be written.",
    )
    parser.add_argument(
        "--no-auto-adjust",
        action="store_false",
        dest="auto_adjust",
        help="Keep Yahoo's raw OHLC prices instead of adjusted OHLC prices.",
    )
    parser.set_defaults(auto_adjust=True)
    return parser.parse_args()


def validate_date(value: str | None, label: str) -> None:
    """Fail early on malformed dates."""
    if value is None:
        return

    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"{label} must use YYYY-MM-DD format: {value}") from exc


def main() -> None:
    args = parse_args()
    validate_date(args.start, "--start")
    validate_date(args.end, "--end")

    print(f"Downloading {len(args.tickers)} ticker(s) to {args.output_dir}")
    for ticker in args.tickers:
        output_path = download_ticker(
            ticker=ticker,
            output_dir=args.output_dir,
            period=args.period,
            start=args.start,
            end=args.end,
            interval=args.interval,
            auto_adjust=args.auto_adjust,
        )
        print(f"Saved {normalize_ticker(ticker)} -> {output_path}")


if __name__ == "__main__":
    main()
