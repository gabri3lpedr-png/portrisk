"""Performance measures: annualised return, Sharpe, Sortino, and a benchmark comparison."""

import numpy as np
import pandas as pd

from portrisk.risk import historical_var, max_drawdown, volatility

# Below this, a risk figure is treated as zero. Computers store decimals
# approximately, so returns that never change can give a volatility of about
# 1e-17 instead of exactly 0. Real daily volatility is near 0.01, far above this.
_ZERO_RISK = 1e-12


def _safe_ratio(reward: float, risk: float) -> float:
    """Divide reward by risk, giving 'unknown' instead of dividing by zero.

    Formula: reward / risk, or NaN if risk is missing or (almost) zero.

    Parameters:
        reward: The top of the fraction, e.g. annual return above cash.
        risk: The bottom of the fraction, e.g. annual volatility.

    Returns:
        The ratio as a float, or NaN.

    Example:
        >>> _safe_ratio(0.04, 0.0)
        nan
    """
    # Dividing by zero risk gives infinity, which would look like a perfect
    # score. With no risk the ratio means nothing, so "unknown" is more honest.
    if pd.isna(risk) or risk < _ZERO_RISK:
        return float("nan")
    return float(reward / risk)


def annualised_return(
    returns: pd.Series | pd.DataFrame, periods: int = 252
) -> float | pd.Series:
    """Calculate the steady yearly growth rate that would give the same end result.

    Formula: (V_n) ^ (periods / n) - 1, where V_n = (1 + R_1) * ... * (1 + R_n)
    is the growth of 1 unit and n is the number of returns. Also called CAGR.

    Parameters:
        returns: SIMPLE returns. A Series, or a DataFrame with one column per asset.
        periods: Number of return periods in a year. 252 for daily returns.

    Returns:
        The annualised return, e.g. 0.08 for 8% a year. A single number for a
        Series, or one number per asset for a DataFrame. NaN with no returns.

    Example:
        Growing to 1.10 over half a year (periods=4, two returns of 0.10 and
        0.0) is 1.10 ** 2 - 1 = 0.21 a year.
    """
    if isinstance(returns, pd.DataFrame):
        # Measure each column on its own, using this same function.
        return returns.apply(annualised_return, periods=periods)

    # count() skips missing days, so a gap does not count as time passing.
    n = returns.count()
    if n == 0:
        return float("nan")

    growth = (1 + returns).prod()
    # periods / n is the number of these stretches that fit in one year.
    return growth ** (periods / n) - 1


def sharpe_ratio(
    returns: pd.Series | pd.DataFrame, risk_free_rate: float = 0.04, periods: int = 252
) -> float | pd.Series:
    """Measure the return earned above cash for each unit of volatility taken.

    Formula: Sharpe = (mean(R) * periods - rf) / (std(R) * sqrt(periods))
    The top is the average annual return above the risk-free rate. The bottom
    is the annualised volatility (see risk.volatility).

    Parameters:
        returns: Daily returns. A Series, or a DataFrame with one column per asset.
        risk_free_rate: Annual return on cash, e.g. 0.04 for 4%.
        periods: Number of return periods in a year.

    Returns:
        The Sharpe ratio. Higher is better, and below 0 means cash did
        better. NaN if the returns never vary.

    Example:
        Returns [0.01, 0.03] with periods=4 and rf=0.04:
        (0.02 * 4 - 0.04) / (0.01414 * 2) = 1.414.
    """
    if isinstance(returns, pd.DataFrame):
        return returns.apply(sharpe_ratio, risk_free_rate=risk_free_rate, periods=periods)

    # The simple average is used, not the compound annualised_return. The
    # mean and the standard deviation then describe the same daily returns,
    # which is how the Sharpe ratio is defined.
    annual_excess = returns.mean() * periods - risk_free_rate
    annual_vol = volatility(returns, periods=periods)
    return _safe_ratio(annual_excess, annual_vol)


def downside_deviation(
    returns: pd.Series | pd.DataFrame,
    annual_target: float = 0.04,
    annualise: bool = True,
    periods: int = 252,
) -> float | pd.Series:
    """Measure how far returns fall short of a target, ignoring gains above it.

    Formula: DD = sqrt( sum(min(R_t - T, 0)^2) / n ) * sqrt(periods)
    T = annual_target / periods, and n counts ALL days, not just the bad ones.
    The last part applies only when annualise is True.

    Parameters:
        returns: Daily returns. A Series, or a DataFrame with one column per asset.
        annual_target: The minimum acceptable annual return, e.g. 0.04.
        annualise: If True, scale the result up to a yearly figure.
        periods: Number of return periods in a year.

    Returns:
        The downside deviation. A single number for a Series, or one number
        per asset for a DataFrame. 0 if no return missed the target.

    Example:
        Returns [0.02, -0.01, 0.03, -0.02] with a target of 0 have shortfalls
        [0, -0.01, 0, -0.02]: sqrt((0.0001 + 0.0004) / 4) = 0.0112 per period.
    """
    target = annual_target / periods

    # clip(upper=0) turns every return that beat the target into 0, so only
    # shortfalls are left. Those days are kept, not dropped, so they still
    # count in n below.
    shortfall = (returns - target).clip(upper=0)

    # mean() divides by n, not n - 1. The target is fixed in advance rather
    # than estimated from the data, so no correction is needed, unlike ddof=1
    # in volatility.
    deviation = np.sqrt((shortfall**2).mean())

    if annualise:
        deviation = deviation * np.sqrt(periods)
    return deviation


def sortino_ratio(
    returns: pd.Series | pd.DataFrame, risk_free_rate: float = 0.04, periods: int = 252
) -> float | pd.Series:
    """Like the Sharpe ratio, but only counts falling short of cash as risk.

    Formula: Sortino = (mean(R) * periods - rf) / downside_deviation(target = rf)
    Large gains raise volatility, which lowers the Sharpe ratio; they do not
    raise downside deviation, so they do not lower the Sortino ratio.

    Parameters:
        returns: Daily returns. A Series, or a DataFrame with one column per asset.
        risk_free_rate: Annual return on cash, also used as the target.
        periods: Number of return periods in a year.

    Returns:
        The Sortino ratio. Higher is better. NaN if no return fell short of
        the risk-free rate.

    Example:
        Returns [0.02, -0.01, 0.03, -0.02] with periods=4 and rf=0:
        (0.005 * 4) / (0.0112 * 2) = 0.894.
    """
    if isinstance(returns, pd.DataFrame):
        return returns.apply(sortino_ratio, risk_free_rate=risk_free_rate, periods=periods)

    annual_excess = returns.mean() * periods - risk_free_rate
    annual_downside = downside_deviation(returns, annual_target=risk_free_rate, periods=periods)
    return _safe_ratio(annual_excess, annual_downside)


def benchmark_comparison(
    portfolio: pd.Series,
    benchmark: pd.Series,
    risk_free_rate: float = 0.04,
    periods: int = 252,
) -> pd.DataFrame:
    """Put the portfolio's main figures next to a benchmark's, such as SPY.

    Formula: none new. Each row applies one existing function to both sets of
    returns, over the dates they have in common.

    Parameters:
        portfolio: Daily portfolio returns, e.g. from portfolio_returns.
        benchmark: Daily benchmark returns.
        risk_free_rate: Annual return on cash, used by Sharpe and Sortino.
        periods: Number of return periods in a year.

    Returns:
        A table with one row per measure and two columns, "Portfolio" and
        "Benchmark". VaR and maximum drawdown are positive losses.

    Example:
        benchmark_comparison(portfolio, spy).loc["Sharpe ratio"] shows both
        Sharpe ratios side by side.
    """
    # join="inner" keeps only dates that both have, and dropna() removes dates
    # where either return is missing, so both are measured over the same days.
    both = pd.concat(
        {"Portfolio": portfolio, "Benchmark": benchmark}, axis=1, join="inner"
    ).dropna()

    # Each function gets the whole two-column table, so each value here is a
    # Series with one number for "Portfolio" and one for "Benchmark".
    rows = {
        "Annualised return": annualised_return(both, periods),
        "Volatility": volatility(both, periods=periods),
        "Sharpe ratio": sharpe_ratio(both, risk_free_rate, periods),
        "Sortino ratio": sortino_ratio(both, risk_free_rate, periods),
        "Maximum drawdown": max_drawdown(both),
        "Historical VaR (95%, 1 day)": historical_var(both, confidence=0.95),
    }
    # Built this way, pandas makes one row per asset; .T flips it to one row per measure.
    return pd.DataFrame(rows).T
