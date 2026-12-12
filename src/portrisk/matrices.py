"""How assets move together: correlation, covariance, and the risk of a mix of assets."""

import numpy as np
import pandas as pd

from portrisk.data import validate_weights


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Measure how closely each pair of assets moves together, from -1 to 1.

    Formula: corr(A, B) = cov(A, B) / (std(A) * std(B))

    Parameters:
        returns: Daily returns, one column per asset.

    Returns:
        A square table with one row and one column per asset. 1 means they
        always move together, 0 means no link, -1 means exact opposites.

    Example:
        Returns A = [0.01, -0.01] and B = [0.02, -0.02] have a correlation of 1.
        B moves twice as far, but always in the same direction.
    """
    # A day counts only if every asset has a return. Otherwise each pair could
    # cover different dates, and the numbers would not be comparable.
    return returns.dropna().corr()


def covariance_matrix(
    returns: pd.DataFrame, annualise: bool = True, periods: int = 252
) -> pd.DataFrame:
    """Measure how pairs of assets move together, including how far they move.

    Formula: cov(A, B) = sum((A_t - mean(A)) * (B_t - mean(B))) / (n - 1) * periods
    The last part applies only when annualise is True.

    Parameters:
        returns: Daily returns, one column per asset.
        annualise: If True, scale the result up to a yearly figure.
        periods: Number of return periods in a year.

    Returns:
        A square table with one row and one column per asset. The diagonal
        holds each asset's variance, which is its volatility squared.

    Example:
        Returns A = [0.01, -0.01] and B = [0.02, -0.02] have a daily covariance
        of (0.01 * 0.02 + 0.01 * 0.02) / 1 = 0.0004.
    """
    # pandas divides by n - 1 by default, matching ddof=1 in risk.volatility.
    cov = returns.dropna().cov()

    if annualise:
        # Variance grows in line with time, so there is no square root here,
        # unlike volatility.
        cov = cov * periods
    return cov


def portfolio_variance(cov: pd.DataFrame, weights: dict[str, float]) -> float:
    """Calculate the variance of a portfolio from its assets' covariances.

    Formula: w' * Cov * w = sum over every pair (i, j) of w_i * w_j * cov(i, j)

    Parameters:
        cov: Covariance matrix, e.g. from covariance_matrix.
        weights: Maps each ticker to its share of the portfolio.

    Returns:
        The portfolio variance, annual if cov is annual.

    Raises:
        ValueError: If the weights are invalid (see validate_weights).

    Example:
        Two unrelated assets with variance 0.04 each, held 50/50, give
        0.25 * 0.04 + 0.25 * 0.04 = 0.02: half the variance of either one.
    """
    checked_weights = validate_weights(weights)

    # Matrix multiplication goes by position, not by name, so the rows and
    # columns must be put in the same order as the weights first.
    tickers = checked_weights.index
    ordered_cov = cov.loc[tickers, tickers]

    # @ is Python's matrix multiplication sign.
    return float(checked_weights @ ordered_cov @ checked_weights)


def portfolio_volatility(cov: pd.DataFrame, weights: dict[str, float]) -> float:
    """Calculate the volatility of a portfolio from its assets' covariances.

    Formula: sqrt(w' * Cov * w)

    Parameters:
        cov: Covariance matrix, e.g. from covariance_matrix.
        weights: Maps each ticker to its share of the portfolio.

    Returns:
        The portfolio volatility, annual if cov is annual. It equals
        volatility(portfolio_returns(...)) on the same days.

    Raises:
        ValueError: If the weights are invalid (see validate_weights).

    Example:
        A portfolio variance of 0.04 is a volatility of 0.2, or 20%.
    """
    variance = portfolio_variance(cov, weights)

    # A perfect hedge has a variance of 0, but rounding can leave about -1e-20,
    # and the square root of a negative number is not a number.
    return float(np.sqrt(max(variance, 0.0)))
