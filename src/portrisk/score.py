"""Risk Score: four metrics combined into one number from 0 (safest) to 100 (riskiest)."""

import pandas as pd

from portrisk.performance import ZERO_RISK, sharpe_ratio
from portrisk.risk import historical_var, max_drawdown, volatility

# Every judgement behind the score is in this one table.
# "safest" scores 0, "riskiest" scores 100, with a straight line in between.
SCORE_SETTINGS = {
    "Volatility": {"safest": 0.0, "riskiest": 0.60, "weight": 0.30},
    "VaR 95% (1 day)": {"safest": 0.0, "riskiest": 0.06, "weight": 0.30},
    "Maximum drawdown": {"safest": 0.0, "riskiest": 0.70, "weight": 0.30},
    "Sharpe ratio": {"safest": 2.0, "riskiest": -0.5, "weight": 0.10},
}


def scale_to_100(value: float, safest: float, riskiest: float) -> float:
    """Turn a metric into a sub-score from 0 to 100.

    Formula: 100 * (value - safest) / (riskiest - safest), limited to 0..100

    Parameters:
        value: The metric, e.g. a volatility of 0.15.
        safest: The value that scores 0.
        riskiest: The value that scores 100. It can be the smaller of the two,
            which is how a high Sharpe ratio gets a low sub-score.

    Returns:
        The sub-score.

    Example:
        >>> scale_to_100(0.15, safest=0.0, riskiest=0.60)
        25.0
    """
    score = 100 * (value - safest) / (riskiest - safest)

    # Without limits, one extreme metric could push the total above 100.
    return float(min(max(score, 0.0), 100.0))


def sub_scores(returns: pd.Series, risk_free: float = 0.04) -> pd.Series:
    """Score each of the four metrics from 0 (safest) to 100 (riskiest).

    Formula: scale_to_100 applied to each metric, using SCORE_SETTINGS.

    The Sharpe ratio measures performance, not risk: a calm fund that earns
    little has a poor Sharpe ratio. It is included because poorly paid risk is
    worse than well paid risk, but it gets only 10% of the weight.

    Parameters:
        returns: SIMPLE daily returns of one portfolio.
        risk_free: Annual return on cash, used by the Sharpe ratio.

    Returns:
        A Series with one sub-score per metric.

    Raises:
        ValueError: If there are fewer than two returns to measure.

    Example:
        A volatility of 15% gives a volatility sub-score of 15 / 60 * 100 = 25.
    """
    if returns.count() < 2:
        raise ValueError("The Risk Score needs at least two daily returns")

    metrics = {
        "Volatility": volatility(returns),
        "VaR 95% (1 day)": historical_var(returns, confidence=0.95),
        "Maximum drawdown": max_drawdown(returns),
        "Sharpe ratio": sharpe_ratio(returns, risk_free),
    }

    scores = {}
    for name, value in metrics.items():
        settings = SCORE_SETTINGS[name]
        scores[name] = scale_to_100(value, settings["safest"], settings["riskiest"])

    # With no volatility, sharpe_ratio returns 0, which would count as 80 points
    # of risk. Returns that never change carry no risk to be badly paid for.
    if metrics["Volatility"] < ZERO_RISK:
        scores["Sharpe ratio"] = 0.0
    return pd.Series(scores)


def risk_score(returns: pd.Series, risk_free: float = 0.04) -> float:
    """Combine the four sub-scores into one Risk Score out of 100.

    Formula: sum of weight * sub-score over the four metrics.

    Parameters:
        returns: SIMPLE daily returns of one portfolio.
        risk_free: Annual return on cash, used by the Sharpe ratio.

    Returns:
        The Risk Score. 0 is safest and 100 is riskiest.

    Raises:
        ValueError: If there are fewer than two returns to measure.

    Example:
        Sub-scores of 25, 25, 25 and 50 give 0.3 * 25 * 3 + 0.1 * 50 = 27.5.
    """
    scores = sub_scores(returns, risk_free)
    weights = pd.Series({name: s["weight"] for name, s in SCORE_SETTINGS.items()})

    # pandas lines the two up by metric name before multiplying.
    return float((scores * weights).sum())


def risk_level(score: float) -> str:
    """Put a Risk Score into words.

    Formula: below 20 is low, below 40 moderate, below 60 high, otherwise very high.
    For scale, SPY scored 28.6 and Bitcoin 81.5 in docs/calibration.md.

    Parameters:
        score: A Risk Score from 0 to 100.

    Returns:
        One of "Low risk", "Moderate risk", "High risk" or "Very high risk".

    Example:
        >>> risk_level(28.6)
        'Moderate risk'
    """
    if score < 20:
        return "Low risk"
    if score < 40:
        return "Moderate risk"
    if score < 60:
        return "High risk"
    return "Very high risk"
