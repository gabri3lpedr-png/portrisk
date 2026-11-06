"""Risk measures: volatility, Value at Risk (VaR), CVaR and drawdown.

Sign convention: every single-number risk measure here is reported so that a
bigger number means more risk. VaR, CVaR and maximum drawdown are therefore
positive losses: a VaR of 0.02 means "a 2% loss". The day-by-day drawdown
series is the one exception. It is a path to plot, so it is shown below zero.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

from portrisk.returns import cumulative_returns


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


def _tail_probability(confidence: float) -> float:
    """Turn a confidence level into the share of worst days that VaR looks at.

    Formula: tail = 1 - confidence

    Parameters:
        confidence: How sure we want to be, strictly between 0 and 1, e.g. 0.95.

    Returns:
        The tail probability, e.g. 0.05 for a confidence of 0.95.

    Raises:
        ValueError: If confidence is not strictly between 0 and 1.

    Example:
        >>> _tail_probability(0.95)
        0.05
    """
    # Typing 95 instead of 0.95 is an easy mistake. Without this check it would
    # quietly give a nonsense answer instead of an error.
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be between 0 and 1, e.g. 0.95, not {confidence}")

    # Computers store 1 - 0.9 as 0.09999999999999998. Rounding removes that
    # tiny error, which could otherwise move the cutoff off an exact data point.
    return round(1 - confidence, 10)


def historical_var(
    returns: pd.Series | pd.DataFrame, confidence: float = 0.95
) -> float | pd.Series:
    """Estimate a one-day loss that is only beaten on the worst (1 - confidence) of days.

    Method: historical. It uses the actual past returns and assumes nothing
    about their shape, so crashes in the data count in full.

    Formula: VaR = -quantile(returns, 1 - confidence)
    The quantile interpolates in a straight line between the two nearest returns.

    Parameters:
        returns: Daily returns. A Series for one asset, or a DataFrame with
            one column per asset.
        confidence: For example 0.95, which looks at the worst 5% of days.

    Returns:
        The VaR as a positive loss for one day: 0.02 means a 2% loss. A single
        number for a Series, or one number per asset for a DataFrame. It is
        negative if even the cutoff day was a gain.

    Raises:
        ValueError: If confidence is not strictly between 0 and 1.

    Example:
        For the 21 returns -0.10, -0.09, ..., 0.10, the 95% VaR is 0.09.
    """
    tail = _tail_probability(confidence)

    # .quantile skips missing days, so a gap in the data does not count as 0%.
    cutoff = returns.quantile(tail)

    # The cutoff is a return, such as -0.02. Flipping the sign reports it as a loss.
    return -cutoff


def historical_cvar(
    returns: pd.Series | pd.DataFrame, confidence: float = 0.95
) -> float | pd.Series:
    """Estimate the average loss on the days that are as bad as the VaR, or worse.

    Also called Expected Shortfall. VaR says where the bad days start; CVaR
    says how bad they are on average, so it notices a crash that VaR ignores.

    Formula: CVaR = -mean(R_t for every R_t <= quantile(returns, 1 - confidence))

    Parameters:
        returns: Daily returns. A Series, or a DataFrame with one column per asset.
        confidence: For example 0.95, which averages the worst 5% of days.

    Returns:
        The CVaR as a positive loss for one day. It is never smaller than the
        historical VaR at the same confidence.

    Raises:
        ValueError: If confidence is not strictly between 0 and 1.

    Example:
        For the 21 returns -0.10, -0.09, ..., 0.10, the 95% CVaR is the
        average of -0.10 and -0.09, reported as 0.095.
    """
    tail = _tail_probability(confidence)
    cutoff = returns.quantile(tail)

    # where() keeps the returns at or below the cutoff and blanks out the rest,
    # so the mean covers only the worst days. In a DataFrame, each column is
    # compared with its own cutoff.
    worst_days = returns.where(returns <= cutoff)
    return -worst_days.mean()


def parametric_var(
    returns: pd.Series | pd.DataFrame, confidence: float = 0.95
) -> float | pd.Series:
    """Estimate VaR by assuming that daily returns follow a normal (bell) curve.

    Method: parametric. Only the mean and standard deviation of the returns
    are used. Real returns have more extreme days than a normal curve, so
    this usually gives a smaller VaR than the historical method.

    Formula: VaR = -(mean + z * std), where z = the point on a standard normal
    curve with (1 - confidence) of the area below it. z = -1.645 for 95%.

    Parameters:
        returns: Daily returns. A Series, or a DataFrame with one column per asset.
        confidence: For example 0.95.

    Returns:
        The VaR as a positive loss for one day.

    Raises:
        ValueError: If confidence is not strictly between 0 and 1.

    Example:
        Mean 0 and standard deviation 0.01 give a 95% VaR of 1.645 * 0.01 = 0.01645.
    """
    tail = _tail_probability(confidence)

    # norm.ppf works backwards from an area to a point: "where on the bell
    # curve is 5% of the area to the left?" The answer is -1.645.
    z = norm.ppf(tail)

    cutoff = returns.mean() + z * returns.std(ddof=1)
    return -cutoff


def parametric_cvar(
    returns: pd.Series | pd.DataFrame, confidence: float = 0.95
) -> float | pd.Series:
    """Estimate CVaR by assuming that daily returns follow a normal (bell) curve.

    Formula: CVaR = -(mean - std * pdf(z) / (1 - confidence)), where z is the
    same point as in parametric_var and pdf(z) is the height of the bell
    curve at that point. For 95%, pdf(z) / 0.05 = 2.063.

    Parameters:
        returns: Daily returns. A Series, or a DataFrame with one column per asset.
        confidence: For example 0.95.

    Returns:
        The CVaR as a positive loss for one day.

    Raises:
        ValueError: If confidence is not strictly between 0 and 1.

    Example:
        Mean 0 and standard deviation 0.01 give a 95% CVaR of 2.063 * 0.01 = 0.02063.
    """
    tail = _tail_probability(confidence)
    z = norm.ppf(tail)

    # On a normal curve, the average of the worst `tail` share of outcomes
    # lies pdf(z) / tail standard deviations below the mean. This is a
    # standard result, so no simulation is needed.
    tail_average = returns.mean() - returns.std(ddof=1) * norm.pdf(z) / tail
    return -tail_average


def drawdown(returns: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Measure, for each day, how far the investment is below its highest value so far.

    Formula: DD_t = V_t / max(1, V_1, ..., V_t) - 1, where V_t is the growth
    of 1 unit of money (see cumulative_returns). The 1 is the starting value.

    Parameters:
        returns: SIMPLE daily returns in date order. A Series, or a DataFrame
            with one column per asset.

    Returns:
        The drawdown on each day, in the same shape: 0 at a new high, and
        negative below it, e.g. -0.20 means 20% below the peak. A missing
        return stays missing, and the next day carries on as if nothing changed.

    Example:
        Returns [0.10, -0.20, 0.10] grow 1 unit to [1.10, 0.88, 0.968], so
        the drawdown is [0, -0.20, -0.12].
    """
    wealth = cumulative_returns(returns)

    # cummax() keeps a running record of the highest value so far. The
    # wealth series starts after the first day, so the starting value of 1
    # is missing from it. clip(lower=1.0) puts it back, otherwise a loss on
    # day one would itself become the first "peak" and never be counted.
    peak = wealth.cummax().clip(lower=1.0)
    return wealth / peak - 1


def max_drawdown(returns: pd.Series | pd.DataFrame) -> float | pd.Series:
    """Find the largest fall from a peak to a later low, over the whole period.

    Formula: MDD = -min(DD_t), using the drawdown series above.

    Parameters:
        returns: SIMPLE daily returns in date order. A Series, or a DataFrame
            with one column per asset.

    Returns:
        The worst drawdown as a positive loss: 0.20 means the investment fell
        20% from a high at some point. 0 if it never fell. A single number for
        a Series, or one number per asset for a DataFrame.

    Example:
        Returns [-0.10, -0.10] fall to 0.81, a maximum drawdown of 0.19.
        Losses compound, so it is not 0.20.
    """
    # min() finds the deepest point. abs() reports it as a positive loss,
    # matching VaR and CVaR, and avoids printing "-0.0" when nothing was lost.
    return abs(drawdown(returns).min())
