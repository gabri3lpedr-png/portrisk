"""Tests for returns.py, using small numbers that can be checked by hand."""

import math

import pandas as pd
import pytest

from riskgauge.returns import (
    cumulative_returns,
    log_returns,
    portfolio_returns,
    simple_returns,
)


def test_simple_returns_series() -> None:
    """110/100 - 1 = 0.10 and 99/110 - 1 = -0.10."""
    prices = pd.Series([100.0, 110.0, 99.0])

    assert list(simple_returns(prices)) == pytest.approx([0.10, -0.10])


def test_simple_returns_dataframe_works_per_column() -> None:
    """Each asset's returns are calculated from its own column."""
    prices = pd.DataFrame({"A": [100.0, 110.0], "B": [50.0, 45.0]})

    result = simple_returns(prices)

    assert result["A"].iloc[0] == pytest.approx(0.10)
    assert result["B"].iloc[0] == pytest.approx(-0.10)


def test_simple_returns_leaves_gap_when_price_is_missing() -> None:
    """A missing price must give missing returns, not a made-up return of 0%."""
    prices = pd.Series([100.0, float("nan"), 110.0])

    assert simple_returns(prices).isna().all()


def test_log_returns() -> None:
    """Multiplying a price by e gives a log return of exactly 1."""
    prices = pd.Series([100.0, 100.0 * math.e, 100.0])

    assert list(log_returns(prices)) == pytest.approx([1.0, -1.0])


def test_portfolio_returns_two_assets() -> None:
    """Day 1: 0.75*0.10 + 0.25*0.20 = 0.125. Day 2: 0.75*-0.10 + 0.25*0 = -0.075."""
    returns = pd.DataFrame({"A": [0.10, -0.10], "B": [0.20, 0.00]})

    result = portfolio_returns(returns, {"A": 0.75, "B": 0.25})

    assert list(result) == pytest.approx([0.125, -0.075])


def test_portfolio_returns_ignores_columns_without_a_weight() -> None:
    """A benchmark column in the same table must not affect the portfolio."""
    returns = pd.DataFrame({"A": [0.10], "B": [0.20], "SPY": [0.99]})

    result = portfolio_returns(returns, {"A": 0.5, "B": 0.5})

    assert list(result) == pytest.approx([0.15])


def test_portfolio_returns_missing_asset_return_gives_missing_day() -> None:
    """A day with an unknown asset return must not be reported as a real number."""
    returns = pd.DataFrame({"A": [0.10, 0.10], "B": [float("nan"), 0.20]})

    result = portfolio_returns(returns, {"A": 0.5, "B": 0.5})

    assert pd.isna(result.iloc[0])
    assert result.iloc[1] == pytest.approx(0.15)


def test_portfolio_returns_rejects_invalid_weights() -> None:
    """Weights that do not sum to 1 must raise an error, not give a wrong answer."""
    returns = pd.DataFrame({"A": [0.10], "B": [0.20]})

    with pytest.raises(ValueError):
        portfolio_returns(returns, {"A": 0.5, "B": 0.6})


def test_cumulative_returns() -> None:
    """1 * 1.10 = 1.10, then 1.10 * 0.90 = 0.99."""
    returns = pd.Series([0.10, -0.10])

    assert list(cumulative_returns(returns)) == pytest.approx([1.10, 0.99])


def test_cumulative_returns_recovers_price_change() -> None:
    """Growth of 1 unit must match the price change over the same period."""
    prices = pd.Series([100.0, 110.0, 99.0])

    growth = cumulative_returns(simple_returns(prices))

    assert growth.iloc[-1] == pytest.approx(99.0 / 100.0)
