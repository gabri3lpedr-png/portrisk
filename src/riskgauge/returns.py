"""Turn prices into returns, and returns into portfolio and cumulative figures."""

import numpy as np
import pandas as pd

from riskgauge.data import validate_weights


def simple_returns(prices: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Calculate the percentage change in price from one day to the next.

    Formula: R_t = P_t / P_(t-1) - 1

    Parameters:
        prices: Prices in date order. A Series for one asset, or a DataFrame
            with one column per asset.

    Returns:
        Simple returns, in the same shape but one row shorter.

    Example:
        Prices [100, 110, 99] give returns [0.10, -0.10].
    """
    # fill_method=None stops pandas inventing a price for a missing day. A gap
    # stays a gap, instead of showing up as a return of exactly 0%.
    returns = prices.pct_change(fill_method=None)

    # The first day has no previous price, so its return is always empty.
    return returns.iloc[1:]


def log_returns(prices: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Calculate the continuously compounded return from one day to the next.

    Formula: r_t = ln(P_t / P_(t-1))

    Parameters:
        prices: Prices in date order. A Series for one asset, or a DataFrame
            with one column per asset.

    Returns:
        Log returns, in the same shape but one row shorter.

    Example:
        Prices [100, 110] give a log return of ln(1.10), about 0.0953.
    """
    # shift(1) moves every price down one row, which lines up each day's price
    # with the previous day's price so that they can be divided.
    returns = np.log(prices / prices.shift(1))

    # The first day has no previous price, so its return is always empty.
    return returns.iloc[1:]


def portfolio_returns(returns: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Calculate the daily return of a portfolio from its assets' returns.

    Assumption: the portfolio is rebalanced every day. Each morning it is reset
    to the target weights, so the same weights apply on every date, and trading
    costs are ignored. A real portfolio drifts as its winners grow.

    Formula: R_p,t = w_1 * R_1,t + w_2 * R_2,t + ... + w_n * R_n,t

    Parameters:
        returns: SIMPLE returns, one column per asset. Columns with no weight
            are ignored. Log returns must not be used, because the formula
            is only correct for simple returns.
        weights: Maps each ticker to its share of the portfolio.

    Returns:
        A Series of daily portfolio returns. The value is missing on any day
        when a held asset has no return.

    Raises:
        ValueError: If the weights are invalid (see validate_weights).

    Example:
        Assets returning 10% and 20%, weighted 0.75 and 0.25, give 12.5%.
    """
    checked_weights = validate_weights(weights)
    weighted_returns = returns[checked_weights.index] * checked_weights

    # By default .sum() counts a missing value as 0, which would quietly report
    # the wrong return. skipna=False leaves that day missing instead.
    return weighted_returns.sum(axis=1, skipna=False)


def cumulative_returns(returns: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Calculate how much 1 unit of money grows to, day by day.

    Formula: V_t = (1 + R_1) * (1 + R_2) * ... * (1 + R_t)

    Parameters:
        returns: SIMPLE returns in date order. Log returns must not be used,
            because they compound by adding rather than multiplying.

    Returns:
        The value of the investment at the end of each day, in the same shape.
        The result starts after the first return, not at 1.

    Example:
        Returns [0.10, -0.10] give [1.10, 0.99]. A 10% gain followed by a 10%
        loss leaves you with less than you started with.
    """
    return (1 + returns).cumprod()
