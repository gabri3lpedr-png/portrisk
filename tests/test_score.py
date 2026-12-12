"""Tests for score.py, using small numbers that can be checked by hand."""

import numpy as np
import pandas as pd
import pytest

from portrisk.risk import volatility
from portrisk.score import SCORE_SETTINGS, risk_level, risk_score, scale_to_100, sub_scores


@pytest.fixture
def calm_returns() -> pd.Series:
    """250 made-up days. The fixed seed gives the same numbers every run."""
    generator = np.random.default_rng(seed=1)
    return pd.Series(generator.normal(loc=0.0003, scale=0.005, size=250))


def test_weights_sum_to_1() -> None:
    """Otherwise the score could never reach 100, or could pass it."""
    total = sum(settings["weight"] for settings in SCORE_SETTINGS.values())

    assert total == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.0, 0.0), (0.15, 25.0), (0.60, 100.0), (0.90, 100.0), (-0.10, 0.0)],
)
def test_scale_to_100_is_a_straight_line_with_limits(value: float, expected: float) -> None:
    """0.15 is a quarter of the way to 0.60. Values past either end stay at 0 or 100."""
    assert scale_to_100(value, safest=0.0, riskiest=0.60) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("sharpe", "expected"), [(3.0, 0.0), (2.0, 0.0), (0.75, 50.0), (-0.5, 100.0), (-2.0, 100.0)]
)
def test_scale_to_100_works_when_higher_is_safer(sharpe: float, expected: float) -> None:
    """For Sharpe the line runs downhill: 0.75 is halfway from 2.0 to -0.5."""
    assert scale_to_100(sharpe, safest=2.0, riskiest=-0.5) == pytest.approx(expected)


def test_sub_scores_by_hand(calm_returns: pd.Series) -> None:
    """The volatility sub-score is the volatility as a share of the 60% anchor."""
    result = sub_scores(calm_returns)

    assert list(result.index) == list(SCORE_SETTINGS)
    assert result["Volatility"] == pytest.approx(volatility(calm_returns) / 0.60 * 100)


def test_risk_score_is_the_weighted_sum_of_the_sub_scores(calm_returns: pd.Series) -> None:
    """30% each for volatility, VaR and drawdown, and 10% for Sharpe."""
    parts = sub_scores(calm_returns)

    expected = (
        0.30 * parts["Volatility"]
        + 0.30 * parts["VaR 95% (1 day)"]
        + 0.30 * parts["Maximum drawdown"]
        + 0.10 * parts["Sharpe ratio"]
    )

    assert risk_score(calm_returns) == pytest.approx(expected)


@pytest.mark.parametrize("daily_return", [0.0, 0.0001556])
def test_zero_volatility_scores_0(daily_return: float) -> None:
    """Cash never moves, so it must score 0 even though its Sharpe ratio is not above 2."""
    assert risk_score(pd.Series([daily_return] * 100)) == pytest.approx(0.0, abs=1e-9)


def test_riskier_returns_score_higher(calm_returns: pd.Series) -> None:
    """The same days with every move four times as large must score higher."""
    assert risk_score(calm_returns * 4) > risk_score(calm_returns)


def test_the_worst_case_scores_100() -> None:
    """Swinging between -20% and +10% a day loses money and passes every anchor."""
    assert risk_score(pd.Series([-0.20, 0.10] * 50)) == pytest.approx(100.0)


@pytest.mark.parametrize("too_few", [[], [0.01], [0.01, float("nan")]])
def test_risk_score_rejects_too_little_data(too_few: list[float]) -> None:
    """A missing metric would count as 0 in the sum and make the portfolio look safe."""
    with pytest.raises(ValueError):
        risk_score(pd.Series(too_few, dtype=float))


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0, "Low risk"),
        (19.9, "Low risk"),
        (20, "Moderate risk"),
        (40, "High risk"),
        (60, "Very high risk"),
        (100, "Very high risk"),
    ],
)
def test_risk_level_boundaries(score: float, expected: str) -> None:
    """A score exactly on a boundary belongs to the higher level."""
    assert risk_level(score) == expected
