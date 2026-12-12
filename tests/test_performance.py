"""Tests for performance.py, using small numbers that can be checked by hand.

Several tests use periods=4, as if each return covered a quarter of a year,
because sqrt(4) = 2 keeps the arithmetic easy to follow on paper.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from portrisk.performance import (
    annualised_return,
    benchmark_comparison,
    beta,
    downside_deviation,
    sharpe_ratio,
    sortino_ratio,
    tracking_error,
)
from portrisk.risk import historical_var, max_drawdown, volatility


def test_annualised_return_compounds() -> None:
    """Two periods of 10%, with periods=1: 1.21 ** (1 / 2) - 1 = 0.10 a period."""
    assert annualised_return(pd.Series([0.10, 0.10]), periods=1) == pytest.approx(0.10)


def test_annualised_return_scales_up_a_part_year() -> None:
    """Half a year of growth to 1.10: 1.10 ** (4 / 2) - 1 = 0.21 over a full year."""
    assert annualised_return(pd.Series([0.10, 0.0]), periods=4) == pytest.approx(0.21)


def test_annualised_return_uses_only_days_with_data() -> None:
    """A missing day must not count as time passing with no gain."""
    returns = pd.Series([0.10, float("nan"), 0.0])

    assert annualised_return(returns, periods=4) == pytest.approx(0.21)


def test_sharpe_ratio_by_hand() -> None:
    """rf is 1.01 ** 4 - 1 a year, so exactly 0.01 a period.

    Excess (0.02 - 0.01) * 4 = 0.04, vol sqrt(0.0002) * 2, so the ratio is sqrt(2).
    """
    returns = pd.Series([0.01, 0.03])

    result = sharpe_ratio(returns, risk_free_rate=1.01**4 - 1, periods=4)

    assert result == pytest.approx(np.sqrt(2))


def test_sharpe_ratio_is_negative_when_returns_trail_cash() -> None:
    """Earning less than the risk-free rate must show up as a negative ratio."""
    returns = pd.Series([0.0, 0.01])

    assert sharpe_ratio(returns, risk_free_rate=0.10, periods=4) < 0


def test_sharpe_ratio_default_risk_free_rate_is_4_percent() -> None:
    """Leaving out the rate gives the same answer as passing 0.04."""
    returns = pd.Series([0.01, 0.03, -0.02])

    assert sharpe_ratio(returns) == pytest.approx(sharpe_ratio(returns, risk_free_rate=0.04))


def test_downside_deviation_by_hand() -> None:
    """Shortfalls 0, -0.01, 0, -0.02: squares sum to 0.0005, and 0.0005 / 4 = 0.000125."""
    returns = pd.Series([0.02, -0.01, 0.03, -0.02])

    result = downside_deviation(returns, annual_target=0.0, annualise=False)

    assert result == pytest.approx(np.sqrt(0.000125))


def test_downside_deviation_annualises() -> None:
    """The annual figure is the per-period figure times sqrt(4) = 2."""
    returns = pd.Series([0.02, -0.01, 0.03, -0.02])

    result = downside_deviation(returns, annual_target=0.0, periods=4)

    assert result == pytest.approx(np.sqrt(0.000125) * 2)


def test_downside_deviation_measures_shortfall_from_the_target() -> None:
    """1.01 ** 4 - 1 a year is 0.01 a period. 0.02 clears it, 0.005 misses by 0.005."""
    returns = pd.Series([0.02, 0.005])

    result = downside_deviation(
        returns, annual_target=1.01**4 - 1, annualise=False, periods=4
    )

    assert result == pytest.approx(np.sqrt(0.005**2 / 2))


def test_downside_deviation_ignores_how_large_the_gains_are() -> None:
    """Bigger gains must not change the downside: only shortfalls count."""
    calm = pd.Series([0.01, -0.01])
    big_gain = pd.Series([0.50, -0.01])

    assert downside_deviation(big_gain, annual_target=0.0) == pytest.approx(
        downside_deviation(calm, annual_target=0.0)
    )


def test_sortino_ratio_by_hand() -> None:
    """Annual return 0.005 * 4 = 0.02, downside sqrt(0.000125) * 2, ratio about 0.8944."""
    returns = pd.Series([0.02, -0.01, 0.03, -0.02])

    result = sortino_ratio(returns, risk_free_rate=0.0, periods=4)

    assert result == pytest.approx(0.02 / (np.sqrt(0.000125) * 2))


def test_sharpe_is_zero_when_returns_never_vary() -> None:
    """No risk means dividing by zero. The answer must be 0, not an error or infinity."""
    assert sharpe_ratio(pd.Series([0.02] * 10)) == 0.0


def test_sortino_is_zero_when_no_return_misses_the_target() -> None:
    """No shortfall means dividing by zero. The answer must be 0, not an error or infinity."""
    assert sortino_ratio(pd.Series([0.02, 0.03]), risk_free_rate=0.0) == 0.0


@pytest.mark.parametrize("measure", [annualised_return, sharpe_ratio, sortino_ratio])
def test_performance_measures_give_one_number_per_asset(measure: Callable) -> None:
    """Each column of a DataFrame must match the same column measured alone."""
    returns = pd.DataFrame({"A": [0.01, -0.03, 0.02], "B": [0.04, -0.01, -0.02]})

    result = measure(returns)

    assert result["A"] == pytest.approx(measure(returns["A"]))
    assert result["B"] == pytest.approx(measure(returns["B"]))


def test_one_asset_without_risk_does_not_affect_the_others() -> None:
    """In a table, only the riskless asset's Sharpe ratio should be 0."""
    returns = pd.DataFrame({"A": [0.01, 0.03], "CASH": [0.02, 0.02]})

    result = sharpe_ratio(returns)

    assert result["A"] > 0
    assert result["CASH"] == 0.0


@pytest.mark.parametrize(
    "measure", [annualised_return, sharpe_ratio, sortino_ratio, downside_deviation]
)
@pytest.mark.parametrize("no_data", [[], [float("nan"), float("nan")]])
def test_performance_measures_are_missing_when_there_is_no_data(
    measure: Callable, no_data: list[float]
) -> None:
    """With nothing to measure, the honest answer is 'unknown', not 0%."""
    assert pd.isna(measure(pd.Series(no_data, dtype=float)))


def test_benchmark_comparison_matches_each_measure_on_its_own() -> None:
    """Every number in the table must equal the function that produced it."""
    portfolio = pd.Series([0.01, -0.03, 0.02, 0.01])
    benchmark = pd.Series([0.02, -0.01, -0.02, 0.03])

    table = benchmark_comparison(portfolio, benchmark, risk_free_rate=0.02)

    assert list(table.columns) == ["Portfolio", "Benchmark"]
    assert table.loc["Annualised return", "Portfolio"] == pytest.approx(
        annualised_return(portfolio)
    )
    assert table.loc["Volatility", "Benchmark"] == pytest.approx(volatility(benchmark))
    assert table.loc["Sharpe ratio", "Portfolio"] == pytest.approx(sharpe_ratio(portfolio, 0.02))
    assert table.loc["Sortino ratio", "Benchmark"] == pytest.approx(sortino_ratio(benchmark, 0.02))
    assert table.loc["Maximum drawdown", "Portfolio"] == pytest.approx(max_drawdown(portfolio))
    assert table.loc["Historical VaR (95%, 1 day)", "Benchmark"] == pytest.approx(
        historical_var(benchmark)
    )


def test_benchmark_comparison_uses_only_dates_both_have() -> None:
    """A fair comparison covers the same days, so the 50% gain on day 1 is left out."""
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    portfolio = pd.Series([0.50, 0.01, 0.02], index=dates)
    benchmark = pd.Series([0.03, 0.01], index=dates[1:])

    table = benchmark_comparison(portfolio, benchmark)

    assert table.loc["Annualised return", "Portfolio"] == pytest.approx(
        annualised_return(portfolio.iloc[1:])
    )


def test_benchmark_comparison_drops_days_missing_from_either_side() -> None:
    """A date that exists but holds no return is treated like a date that is absent."""
    portfolio = pd.Series([0.50, 0.01, 0.02])
    benchmark = pd.Series([float("nan"), 0.03, 0.01])

    table = benchmark_comparison(portfolio, benchmark)

    assert table.loc["Annualised return", "Portfolio"] == pytest.approx(
        annualised_return(portfolio.iloc[1:])
    )


def test_beta_by_hand() -> None:
    """Always moving twice as far as the benchmark is a beta of 2, whatever is added on top."""
    benchmark = pd.Series([0.01, -0.02, 0.03])

    assert beta(benchmark * 2 + 0.001, benchmark) == pytest.approx(2.0)


def test_beta_is_undefined_for_a_flat_benchmark() -> None:
    """If the benchmark never moves, there is nothing to respond to."""
    assert pd.isna(beta(pd.Series([0.01, 0.02]), pd.Series([0.01, 0.01])))


def test_tracking_error_by_hand() -> None:
    """Differences 0.01 and 0.03: std sqrt(0.0002), times sqrt(4) = 2."""
    portfolio = pd.Series([0.03, 0.04])
    benchmark = pd.Series([0.02, 0.01])

    assert tracking_error(portfolio, benchmark, periods=4) == pytest.approx(np.sqrt(0.0002) * 2)


def test_benchmark_comparison_measures_the_portfolio_against_the_benchmark() -> None:
    """Twice the benchmark: beta 2, correlation 1. The benchmark against itself: 1, 1, 0."""
    benchmark = pd.Series([0.01, -0.02, 0.03])
    portfolio = benchmark * 2

    table = benchmark_comparison(portfolio, benchmark)

    assert table.loc["Beta", "Portfolio"] == pytest.approx(2.0)
    assert table.loc["Correlation", "Portfolio"] == pytest.approx(1.0)
    # The gap between the two is the benchmark itself, so it has the same volatility.
    assert table.loc["Tracking error", "Portfolio"] == pytest.approx(volatility(benchmark))
    assert table.loc["Beta", "Benchmark"] == pytest.approx(1.0)
    assert table.loc["Correlation", "Benchmark"] == pytest.approx(1.0)
    assert table.loc["Tracking error", "Benchmark"] == pytest.approx(0.0)
