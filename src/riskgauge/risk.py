"""Risk measures. Stage 1 covers volatility. VaR, CVaR and drawdown come in Stage 2."""

import numpy as np
import pandas as pd


def volatility(
    returns: pd.Series | pd.DataFrame, annualise: bool = True, periods: int = 252
) -> float | pd.Series:
    """Measure how much returns move around their average.

    Formula: vol = sqrt( sum((R_t - mean)^2) / (n - 1) ) * sqrt(periods)
    The last part applies only when annualise is True.

    Parameters:
        returns: Daily returns. A Series for one asset, or a DataFrame with
            one column per asset.
        annualise: If True, scale the result up to a yearly figure.
        periods: Number of return periods in a year. 252 is the usual number
            of trading days.

    Returns:
        A single number for a Series, or a Series with one number per asset
        for a DataFrame.

    Example:
        Returns [0.01, 0.03] have a daily volatility of about 0.0141, which
        annualises to about 0.2245.
    """
    # ddof=1 divides by n - 1 rather than n. We only have a sample of history,
    # and dividing by n would slightly underestimate the true volatility.
    vol = returns.std(ddof=1)

    if annualise:
        # Variance grows in line with time if returns are independent from day
        # to day. Volatility is the square root of variance, so it grows with
        # the square root of time.
        vol = vol * np.sqrt(periods)
    return vol


def rolling_volatility(
    returns: pd.Series | pd.DataFrame,
    window: int = 21,
    annualise: bool = True,
    periods: int = 252,
) -> pd.Series | pd.DataFrame:
    """Measure volatility over a moving window, to show how risk changes over time.

    Formula: for each day t, the volatility formula applied to the last
    `window` returns, ending on day t.

    Parameters:
        returns: Daily returns. A Series or a DataFrame with one column per asset.
        window: Number of days in each window. 21 is roughly one trading month.
        annualise: If True, scale the result up to a yearly figure.
        periods: Number of return periods in a year.

    Returns:
        Rolling volatility, in the same shape as the input. The first
        window - 1 values are missing, because a full window is not yet available.

    Example:
        Returns [0.01, 0.03, 0.03] with window=2 and annualise=False give
        [missing, 0.0141, 0.0].
    """
    vol = returns.rolling(window).std(ddof=1)

    if annualise:
        vol = vol * np.sqrt(periods)
    return vol
