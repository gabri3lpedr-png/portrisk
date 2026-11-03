"""Tests for risk.py, using small numbers that can be checked by hand."""

import numpy as np
import pandas as pd
import pytest

from riskgauge.risk import rolling_volatility, volatility


def test_volatility_matches_numpy_std_with_ddof_1() -> None:
    """Annualised volatility equals numpy's sample std times sqrt(252)."""
    values = [0.01, -0.02, 0.03, 0.005, -0.01]

    result = volatility(pd.Series(values))

    assert result == pytest.approx(np.std(values, ddof=1) * np.sqrt(252))


def test_volatility_by_hand() -> None:
    """Mean of [0.01, 0.03] is 0.02, so variance = (0.01^2 + 0.01^2) / 1 = 0.0002."""
    result = volatility(pd.Series([0.01, 0.03]), annualise=False)

    assert result == pytest.approx(np.sqrt(0.0002))


def test_volatility_uses_periods() -> None:
    """Monthly data with periods=12 scales by sqrt(12), not sqrt(252)."""
    returns = pd.Series([0.01, 0.03])

    result = volatility(returns, periods=12)

    assert result == pytest.approx(volatility(returns, annualise=False) * np.sqrt(12))


def test_volatility_dataframe_gives_one_number_per_asset() -> None:
    """A DataFrame gives a Series labelled by asset. A constant return has no volatility."""
    returns = pd.DataFrame({"A": [0.01, 0.03], "B": [0.02, 0.02]})

    result = volatility(returns, annualise=False)

    assert result["A"] == pytest.approx(np.sqrt(0.0002))
    assert result["B"] == pytest.approx(0.0)


def test_rolling_volatility_by_hand() -> None:
    """The first value has no full window. Then [0.01, 0.03], then the constant [0.03, 0.03]."""
    returns = pd.Series([0.01, 0.03, 0.03])

    result = rolling_volatility(returns, window=2, annualise=False)

    assert pd.isna(result.iloc[0])
    assert result.iloc[1] == pytest.approx(np.sqrt(0.0002))
    assert result.iloc[2] == pytest.approx(0.0)


def test_rolling_volatility_annualises() -> None:
    """The annualised figure is the daily figure times sqrt(252)."""
    returns = pd.Series([0.01, 0.03])

    result = rolling_volatility(returns, window=2)

    assert result.iloc[1] == pytest.approx(np.sqrt(0.0002) * np.sqrt(252))


def test_rolling_volatility_keeps_input_shape() -> None:
    """The result has one value per input row, so it lines up with the dates."""
    returns = pd.DataFrame({"A": [0.01, 0.02, 0.03], "B": [0.03, 0.02, 0.01]})

    result = rolling_volatility(returns, window=2)

    assert result.shape == returns.shape
