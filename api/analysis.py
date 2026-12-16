"""Turn an API request into risk figures, using the portrisk library.

This file holds no web code and no payment code, so it can be tested on its
own. The buyer sends the prices, so the API never downloads or resells
anyone else's market data: it sells the calculation, not the data.
"""

import math

import pandas as pd

from api.schemas import AssetMetrics, PortfolioMetrics, RiskRequest, RiskResponse
from portrisk.matrices import correlation_matrix
from portrisk.performance import annualised_return, sharpe_ratio, sortino_ratio
from portrisk.returns import portfolio_returns, simple_returns
from portrisk.risk import historical_cvar, historical_var, max_drawdown, parametric_var, volatility
from portrisk.score import risk_level, risk_score, sub_scores


def clean_number(value: float, decimals: int = 6) -> float | None:
    """Make a number safe to send as JSON.

    Formula: round(value, decimals), or None if the value is missing.

    JSON has no way to write NaN or infinity, so sending one would crash the
    response. None becomes "null", which every JSON reader understands.

    Parameters:
        value: Any number from the portrisk library.
        decimals: How many decimal places to keep.

    Returns:
        The rounded number, or None if it was NaN or infinite.

    Example:
        >>> clean_number(0.123456789)
        0.123457
    """
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        return None
    return round(number, decimals)


def portfolio_metrics(returns: pd.Series, request: RiskRequest) -> PortfolioMetrics:
    """Measure the whole portfolio's risk and return.

    Formula: each figure comes from the portrisk function of the same name.

    Parameters:
        returns: Daily SIMPLE returns of the portfolio.
        request: The original request, for the confidence and risk-free rate.

    Returns:
        A PortfolioMetrics object.

    Example:
        A portfolio with 15% annual volatility gets annual_volatility = 0.15.
    """
    confidence = request.confidence
    rate = request.risk_free_rate
    return PortfolioMetrics(
        annual_volatility=clean_number(volatility(returns)),
        var_1d=clean_number(historical_var(returns, confidence)),
        cvar_1d=clean_number(historical_cvar(returns, confidence)),
        parametric_var_1d=clean_number(parametric_var(returns, confidence)),
        max_drawdown=clean_number(max_drawdown(returns)),
        annualised_return=clean_number(annualised_return(returns)),
        sharpe_ratio=clean_number(sharpe_ratio(returns, rate)),
        sortino_ratio=clean_number(sortino_ratio(returns, rate)),
    )


def asset_metrics(asset_returns: pd.DataFrame, confidence: float) -> dict[str, AssetMetrics]:
    """Measure each asset's risk on its own.

    Formula: volatility, historical VaR and maximum drawdown, one asset at a time.

    Parameters:
        asset_returns: Daily SIMPLE returns, one column per asset.
        confidence: Confidence level for VaR, e.g. 0.95.

    Returns:
        A dictionary from ticker to that asset's AssetMetrics.

    Example:
        {"AAPL": AssetMetrics(annual_volatility=0.27, var_1d=0.025, max_drawdown=0.31)}
    """
    # The portrisk functions accept a whole DataFrame and return one number
    # per column, so each measure is worked out once for every asset.
    vols = volatility(asset_returns)
    vars_ = historical_var(asset_returns, confidence)
    drawdowns = max_drawdown(asset_returns)

    results = {}
    for ticker in asset_returns.columns:
        results[ticker] = AssetMetrics(
            annual_volatility=clean_number(vols[ticker]),
            var_1d=clean_number(vars_[ticker]),
            max_drawdown=clean_number(drawdowns[ticker]),
        )
    return results


def correlation_table(asset_returns: pd.DataFrame) -> dict[str, dict[str, float | None]]:
    """Show how closely each pair of assets moves together, as plain nested dictionaries.

    Formula: Pearson correlation of daily returns, from portrisk.matrices.

    Parameters:
        asset_returns: Daily SIMPLE returns, one column per asset.

    Returns:
        {ticker: {other_ticker: correlation}}. 1 means they always move together.

    Example:
        {"AAPL": {"AAPL": 1.0, "TLT": -0.12}, "TLT": {"AAPL": -0.12, "TLT": 1.0}}
    """
    matrix = correlation_matrix(asset_returns)
    table = {}
    for row in matrix.index:
        table[row] = {column: clean_number(matrix.loc[row, column], 4) for column in matrix.columns}
    return table


def analyse(request: RiskRequest) -> RiskResponse:
    """Run the full portrisk analysis on one request.

    Formula: prices -> simple returns -> portfolio returns -> metrics and Risk Score.

    Parameters:
        request: A RiskRequest that has already passed its checks.

    Returns:
        A RiskResponse, ready to send back as JSON.

    Raises:
        ValueError: If the weights are invalid (see portrisk.data.validate_weights).

    Example:
        A 60/40 portfolio of AAPL and TLT gets one Risk Score, plus figures
        for the portfolio and for each asset.
    """
    # Only the assets that have a weight matter. Extra price columns are ignored.
    tickers = list(request.weights)
    prices = pd.DataFrame({ticker: request.prices[ticker] for ticker in tickers})

    asset_returns = simple_returns(prices)
    returns = portfolio_returns(asset_returns, request.weights)
    score = risk_score(returns, request.risk_free_rate)

    return RiskResponse(
        risk_score=round(score, 2),
        risk_level=risk_level(score),
        sub_scores={
            name: round(value, 2)
            for name, value in sub_scores(returns, request.risk_free_rate).items()
        },
        portfolio=portfolio_metrics(returns, request),
        assets=asset_metrics(asset_returns, request.confidence),
        correlation=correlation_table(asset_returns),
        days_analysed=len(returns),
        confidence=request.confidence,
    )
