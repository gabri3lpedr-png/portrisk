"""Tests for matrices.py, using small numbers that can be checked by hand."""

import numpy as np
import pandas as pd
import pytest

from portrisk.matrices import (
    correlation_matrix,
    covariance_matrix,
    portfolio_variance,
    portfolio_volatility,
)
from portrisk.returns import portfolio_returns
from portrisk.risk import volatility


@pytest.fixture
def random_returns() -> pd.DataFrame:
    """500 made-up days for three assets. The fixed seed gives the same numbers every run."""
    generator = np.random.default_rng(seed=1)
    values = generator.normal(loc=0.0005, scale=0.01, size=(500, 3))
    return pd.DataFrame(values, columns=["A", "B", "C"])


def test_correlation_of_assets_that_move_together_or_apart() -> None:
    """B is always twice A, and C is always the opposite of A."""
    a = pd.Series([0.01, -0.02, 0.03])
    returns = pd.DataFrame({"A": a, "B": a * 2, "C": -a})

    result = correlation_matrix(returns)

    assert result.loc["A", "A"] == pytest.approx(1.0)
    assert result.loc["A", "B"] == pytest.approx(1.0)
    assert result.loc["A", "C"] == pytest.approx(-1.0)


def test_covariance_by_hand() -> None:
    """Means are 0, so cov(A, B) = (0.01 * 0.02 + 0.01 * 0.02) / (2 - 1) = 0.0004."""
    returns = pd.DataFrame({"A": [0.01, -0.01], "B": [0.02, -0.02]})

    result = covariance_matrix(returns, annualise=False)

    assert result.loc["A", "B"] == pytest.approx(0.0004)
    assert result.loc["A", "A"] == pytest.approx(0.0002)


def test_covariance_annualises_by_the_number_of_periods() -> None:
    """Variance grows in line with time, so the yearly figure is 4 times, not sqrt(4) times."""
    returns = pd.DataFrame({"A": [0.01, -0.01], "B": [0.02, -0.02]})

    result = covariance_matrix(returns, periods=4)

    assert result.loc["A", "B"] == pytest.approx(0.0016)


def test_covariance_diagonal_is_volatility_squared(random_returns: pd.DataFrame) -> None:
    """An asset's covariance with itself is its variance."""
    cov = covariance_matrix(random_returns)

    assert cov.loc["A", "A"] == pytest.approx(volatility(random_returns["A"]) ** 2)


def test_matrices_use_only_days_every_asset_has() -> None:
    """The last day has no return for B, so it must not affect A either."""
    returns = pd.DataFrame({"A": [0.01, -0.01, 0.50], "B": [0.02, -0.02, float("nan")]})

    pd.testing.assert_frame_equal(covariance_matrix(returns), covariance_matrix(returns.iloc[:2]))
    pd.testing.assert_frame_equal(correlation_matrix(returns), correlation_matrix(returns.iloc[:2]))


def test_portfolio_variance_by_hand() -> None:
    """0.25 * 0.04 + 0.25 * 0.16 + 2 * 0.25 * 0.02 = 0.06."""
    cov = pd.DataFrame([[0.04, 0.02], [0.02, 0.16]], index=["A", "B"], columns=["A", "B"])

    assert portfolio_variance(cov, {"A": 0.5, "B": 0.5}) == pytest.approx(0.06)


def test_portfolio_variance_matches_weights_by_name_not_position() -> None:
    """Writing the weights in another order must not change which asset gets which."""
    cov = pd.DataFrame([[0.04, 0.0], [0.0, 0.16]], index=["A", "B"], columns=["A", "B"])

    result = portfolio_variance(cov, {"B": 0.0, "A": 1.0})

    assert result == pytest.approx(0.04)


def test_portfolio_volatility_equals_volatility_of_portfolio_returns(
    random_returns: pd.DataFrame,
) -> None:
    """Two routes to the same number: via the matrix, and via the daily portfolio returns."""
    weights = {"A": 0.5, "B": 0.3, "C": 0.2}

    from_matrix = portfolio_volatility(covariance_matrix(random_returns), weights)
    from_returns = volatility(portfolio_returns(random_returns, weights))

    assert from_matrix == pytest.approx(from_returns, abs=1e-10)


def test_perfect_opposites_cancel_out() -> None:
    """Held 50/50, every gain in A is matched by an equal loss in B, so there is no risk."""
    a = pd.Series([0.01, -0.02, 0.03, 0.005])
    returns = pd.DataFrame({"A": a, "B": -a})

    result = portfolio_volatility(covariance_matrix(returns), {"A": 0.5, "B": 0.5})

    assert result == pytest.approx(0.0, abs=1e-10)


def test_portfolio_volatility_rejects_bad_weights() -> None:
    """Weights that do not sum to 1 would give a wrong answer without any warning."""
    cov = pd.DataFrame([[0.04]], index=["A"], columns=["A"])

    with pytest.raises(ValueError):
        portfolio_volatility(cov, {"A": 0.5})
