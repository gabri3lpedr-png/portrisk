"""Tests for risk.py, using small numbers that can be checked by hand."""

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from portrisk.returns import simple_returns
from portrisk.risk import (
    drawdown,
    historical_cvar,
    historical_var,
    max_drawdown,
    parametric_cvar,
    parametric_var,
    rolling_volatility,
    volatility,
)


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


# Stage 2: VaR, CVaR and drawdown.

# -0.10, -0.09, ... 0.10: 21 evenly spaced returns. The 5% quantile sits exactly
# on the second-worst value, which makes the answers easy to check by hand.
EVENLY_SPACED = pd.Series([i / 100 for i in range(-10, 11)])


def test_historical_var_by_hand() -> None:
    """Position 0.05 * (21 - 1) = 1, the second-worst return, -0.09. VaR is that loss."""
    assert historical_var(EVENLY_SPACED, confidence=0.95) == pytest.approx(0.09)


def test_historical_var_interpolates_between_returns() -> None:
    """Position 0.10 * 4 = 0.4, so -0.04 + 0.4 * (-0.02 - -0.04) = -0.032."""
    returns = pd.Series([-0.04, -0.02, 0.0, 0.02, 0.04])

    assert historical_var(returns, confidence=0.90) == pytest.approx(0.032)


def test_historical_var_can_be_negative_when_every_day_is_a_gain() -> None:
    """The cutoff is a 1% gain, so the honest answer is a VaR of -0.01, not 0."""
    returns = pd.Series([0.01] * 5)

    assert historical_var(returns) == pytest.approx(-0.01)


def test_historical_var_ignores_missing_days() -> None:
    """A missing day is not a real return, so it must not change the answer."""
    with_gap = pd.concat([EVENLY_SPACED, pd.Series([float("nan")])], ignore_index=True)

    assert historical_var(with_gap) == pytest.approx(historical_var(EVENLY_SPACED))


def test_historical_cvar_by_hand() -> None:
    """The returns at or below -0.09 are -0.10 and -0.09, which average -0.095."""
    assert historical_cvar(EVENLY_SPACED, confidence=0.95) == pytest.approx(0.095)


def test_historical_cvar_keeps_the_cutoff_day_despite_rounding_error() -> None:
    """1 - 0.8 is stored as 0.1999..., which must not push -0.03 out of the tail.

    Position 0.2 * 10 = 2, the third-worst return. The tail is -0.05, -0.04
    and -0.03, which average -0.04.
    """
    returns = pd.Series([i / 100 for i in range(-5, 6)])

    assert historical_cvar(returns, confidence=0.80) == pytest.approx(0.04)


def test_cvar_is_never_smaller_than_var() -> None:
    """CVaR averages the days beyond the VaR cutoff, so it cannot be a smaller loss."""
    returns = pd.Series([-0.07, -0.03, -0.01, 0.0, 0.02, 0.04])

    assert historical_cvar(returns) >= historical_var(returns)


def test_parametric_var_by_hand() -> None:
    """Mean 0.02 and sample std sqrt(0.0002): VaR = -(mean - 1.644854 * std)."""
    returns = pd.Series([0.01, 0.03])

    expected = -(0.02 - 1.644854 * np.sqrt(0.0002))
    assert parametric_var(returns, confidence=0.95) == pytest.approx(expected, abs=1e-6)


def test_parametric_cvar_by_hand() -> None:
    """At 95%, the normal curve gives 0.103136 / 0.05 = 2.062713 standard deviations."""
    returns = pd.Series([0.01, 0.03])

    expected = -0.02 + 2.062713 * np.sqrt(0.0002)
    assert parametric_cvar(returns, confidence=0.95) == pytest.approx(expected, abs=1e-6)


ALL_VAR_AND_CVAR = [historical_var, historical_cvar, parametric_var, parametric_cvar]


@pytest.mark.parametrize("var_or_cvar", ALL_VAR_AND_CVAR)
def test_var_and_cvar_give_one_number_per_asset(var_or_cvar: Callable) -> None:
    """Each column of a DataFrame must match the same column measured alone."""
    returns = pd.DataFrame({"A": EVENLY_SPACED, "B": EVENLY_SPACED * 2})

    result = var_or_cvar(returns)

    assert result["A"] == pytest.approx(var_or_cvar(returns["A"]))
    assert result["B"] == pytest.approx(var_or_cvar(returns["B"]))


@pytest.mark.parametrize("var_or_cvar", ALL_VAR_AND_CVAR)
@pytest.mark.parametrize("bad_confidence", [0.0, 1.0, 95.0, -0.5])
def test_var_and_cvar_reject_bad_confidence(var_or_cvar: Callable, bad_confidence: float) -> None:
    """Typing 95 instead of 0.95 is an easy mistake, and must raise an error."""
    with pytest.raises(ValueError):
        var_or_cvar(EVENLY_SPACED, confidence=bad_confidence)


def test_drawdown_by_hand() -> None:
    """Wealth 1.10, 0.88, 0.968 against a peak of 1.10 gives 0, -0.20, -0.12."""
    returns = pd.Series([0.10, -0.20, 0.10])

    assert list(drawdown(returns)) == pytest.approx([0.0, -0.20, -0.12])


def test_drawdown_counts_a_loss_on_the_first_day() -> None:
    """The investor starts at 1, so falling to 0.90 on day one is already 10% down."""
    returns = pd.Series([-0.10, 0.05])

    assert list(drawdown(returns)) == pytest.approx([-0.10, -0.055])


def test_drawdown_resets_at_a_new_peak() -> None:
    """Wealth 0.5, 1.5, 1.2: the last day is measured from 1.5, the newest peak."""
    returns = pd.Series([-0.50, 2.00, -0.20])

    assert list(drawdown(returns)) == pytest.approx([-0.50, 0.0, -0.20])


def test_max_drawdown_is_the_worst_fall_as_a_positive_number() -> None:
    """The worst point is -0.20, even though the last day has partly recovered."""
    returns = pd.Series([0.10, -0.20, 0.10])

    assert max_drawdown(returns) == pytest.approx(0.20)


def test_max_drawdown_from_prices_by_hand() -> None:
    """Prices 100, 120, 90, 110: the worst fall is 120 to 90, which is 25%."""
    returns = simple_returns(pd.Series([100.0, 120.0, 90.0, 110.0]))

    assert max_drawdown(returns) == pytest.approx(0.25)


def test_max_drawdown_spans_several_days() -> None:
    """Two 10% falls in a row compound: 1 - 0.9 * 0.9 = 0.19, not 0.20."""
    returns = pd.Series([-0.10, -0.10])

    assert max_drawdown(returns) == pytest.approx(0.19)


def test_max_drawdown_is_zero_when_wealth_only_rises() -> None:
    """No day is below its peak, so nothing was lost."""
    assert max_drawdown(pd.Series([0.01, 0.02])) == 0.0


def test_max_drawdown_gives_one_number_per_asset() -> None:
    """A DataFrame gives a Series labelled by asset."""
    returns = pd.DataFrame({"A": [-0.10, 0.20], "B": [0.10, 0.10]})

    result = max_drawdown(returns)

    assert result["A"] == pytest.approx(0.10)
    assert result["B"] == 0.0


@pytest.mark.parametrize("measure", [*ALL_VAR_AND_CVAR, max_drawdown])
@pytest.mark.parametrize("no_data", [[], [float("nan"), float("nan")]])
def test_risk_measures_are_missing_when_there_is_no_data(
    measure: Callable, no_data: list[float]
) -> None:
    """With nothing to measure, the honest answer is 'unknown', not 0% risk."""
    assert pd.isna(measure(pd.Series(no_data, dtype=float)))
