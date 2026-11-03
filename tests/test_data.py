"""Tests for data.py. yf.download is replaced by a fake, so no test uses the network."""

from pathlib import Path

import pandas as pd
import pytest

from riskgauge.data import load_prices, validate_weights


def fake_download(tickers: list[str], **kwargs: object) -> pd.DataFrame:
    """Imitate yf.download: two column levels, alphabetical tickers, one empty row."""
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    columns = pd.MultiIndex.from_product([["Close"], sorted(tickers)])
    values = [[100.0 + i] * len(tickers) for i in range(3)]
    values[2] = [float("nan")] * len(tickers)
    return pd.DataFrame(values, index=dates, columns=columns)


def test_load_prices_returns_requested_columns_and_drops_empty_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Columns follow the requested order, and the all-missing row is removed."""
    monkeypatch.setattr("riskgauge.data.yf.download", fake_download)

    prices = load_prices(["MSFT", "AAPL"], "2024-01-02", "2024-01-05", cache_dir=tmp_path)

    assert list(prices.columns) == ["MSFT", "AAPL"]
    assert list(prices["AAPL"]) == [100.0, 101.0]
    assert isinstance(prices.index, pd.DatetimeIndex)


def test_load_prices_second_call_uses_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repeat request is served from the CSV, even with tickers in a new order."""
    monkeypatch.setattr("riskgauge.data.yf.download", fake_download)
    first = load_prices(["AAPL", "MSFT"], "2024-01-02", "2024-01-05", cache_dir=tmp_path)

    def fail_if_called(*args: object, **kwargs: object) -> None:
        """Stand in for a download that must not happen."""
        raise AssertionError("The cache should have been used")

    monkeypatch.setattr("riskgauge.data.yf.download", fail_if_called)
    second = load_prices(["MSFT", "AAPL"], "2024-01-02", "2024-01-05", cache_dir=tmp_path)

    pd.testing.assert_frame_equal(first, second[["AAPL", "MSFT"]])


def test_load_prices_rejects_ticker_with_no_data_and_does_not_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ticker with no prices raises an error and leaves nothing in the cache."""

    def download_with_bad_ticker(tickers: list[str], **kwargs: object) -> pd.DataFrame:
        """Imitate yfinance when one of the tickers failed: its column is all missing."""
        data = fake_download(tickers)
        data[("Close", "BADTICKER")] = float("nan")
        return data

    monkeypatch.setattr("riskgauge.data.yf.download", download_with_bad_ticker)

    with pytest.raises(ValueError, match="BADTICKER"):
        load_prices(["AAPL", "BADTICKER"], "2024-01-02", "2024-01-05", cache_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_load_prices_rejects_empty_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A completely empty download raises an error and leaves nothing in the cache."""
    monkeypatch.setattr("riskgauge.data.yf.download", lambda *a, **k: pd.DataFrame())

    with pytest.raises(ValueError, match="No data"):
        load_prices(["AAPL"], "2024-01-02", "2024-01-05", cache_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_validate_weights_returns_series_for_good_input() -> None:
    """Valid weights come back as a Series labelled by ticker."""
    weights = validate_weights({"AAPL": 0.6, "MSFT": 0.4})

    assert isinstance(weights, pd.Series)
    assert weights["AAPL"] == 0.6
    assert weights["MSFT"] == 0.4


def test_validate_weights_allows_tiny_rounding_error() -> None:
    """A sum that is off by less than 1e-6 is treated as rounding, not a mistake."""
    weights = validate_weights({"AAPL": 0.5, "MSFT": 0.5000001})

    assert weights.sum() == pytest.approx(1.0000001)


@pytest.mark.parametrize(
    "bad_weights",
    [
        {"AAPL": 0.5, "MSFT": 0.4},  # sums to 0.9
        {"AAPL": 0.5, "MSFT": 0.6},  # sums to 1.1
        {"AAPL": 1.5, "MSFT": -0.5},  # sums to 1, but one weight is negative
        {"AAPL": 1.0, "MSFT": float("nan")},  # .sum() alone would ignore the NaN
        {"AAPL": 0.5, "MSFT": 0.50001},  # off by more than the tolerance
        {},  # no assets at all
    ],
)
def test_validate_weights_rejects_bad_input(bad_weights: dict[str, float]) -> None:
    """Each of these invalid portfolios must raise a ValueError."""
    with pytest.raises(ValueError):
        validate_weights(bad_weights)
