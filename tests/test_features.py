import pandas as pd

from marketpulse_ai.features.build_features import (
    FEATURE_COLUMNS,
    add_technical_features,
    calculate_rsi,
)


def make_price_data(rows: int = 80) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=rows)
    close = pd.Series([100 + index + ((index % 5) - 2) for index in range(rows)])
    return pd.DataFrame(
        {
            "Date": dates,
            "Close": close,
            "High": close + 1,
            "Low": close - 1,
            "Open": close - 0.5,
            "Volume": [1_000_000 + index * 1_000 for index in range(rows)],
        }
    )


def test_calculate_rsi_bounds() -> None:
    rsi = calculate_rsi(make_price_data()["Close"])
    usable_rsi = rsi.dropna()

    assert not usable_rsi.empty
    assert usable_rsi.between(0, 100).all()


def test_add_technical_features_includes_rsi_and_macd() -> None:
    features = add_technical_features(make_price_data())

    for column in ["rsi_14", "macd", "macd_signal", "macd_hist"]:
        assert column in features.columns
        assert column in FEATURE_COLUMNS
        assert features[column].notna().any()

