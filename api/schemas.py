"""The shape of what the API accepts and returns.

pydantic checks every request against these classes before any maths runs.
A bad request gets a clear error message instead of a crash halfway through.
"""

from pydantic import BaseModel, Field, model_validator

# Limits keep one request small enough for a $5-a-month server.
# 2,520 prices is about 10 years of trading days.
MIN_PRICES = 30
MAX_PRICES = 2520
MAX_ASSETS = 50


class RiskRequest(BaseModel):
    """A portfolio to analyse: its price history and how much of each asset it holds."""

    prices: dict[str, list[float]] = Field(
        description=(
            "Daily closing prices for each ticker, oldest first. Every ticker needs "
            f"the same number of prices, between {MIN_PRICES} and {MAX_PRICES}."
        ),
        examples=[{"AAPL": [190.1, 191.5, 189.8], "TLT": [92.4, 92.1, 92.9]}],
    )
    weights: dict[str, float] = Field(
        description="Share of the portfolio in each ticker. Must be 0 or more and sum to 1.",
        examples=[{"AAPL": 0.6, "TLT": 0.4}],
    )
    risk_free_rate: float = Field(
        default=0.04, ge=-0.05, le=0.25, description="Annual return on cash, e.g. 0.04 for 4%."
    )
    confidence: float = Field(
        default=0.95, gt=0.5, lt=1.0, description="Confidence level for VaR and CVaR, e.g. 0.95."
    )

    @model_validator(mode="after")
    def check_prices_and_weights(self) -> "RiskRequest":
        """Reject requests the maths cannot handle, with a message that says why.

        Formula: none. These are plain rules about the input.

        Returns:
            The same request, if every rule passes.

        Raises:
            ValueError: If a rule is broken. FastAPI turns this into a 422 error.

        Example:
            Weights for "AAPL" with no AAPL prices are rejected.
        """
        if len(self.prices) > MAX_ASSETS:
            raise ValueError(f"At most {MAX_ASSETS} tickers per request")

        missing = set(self.weights) - set(self.prices)
        if missing:
            raise ValueError(f"No prices were sent for: {sorted(missing)}")

        lengths = {len(series) for series in self.prices.values()}
        if len(lengths) != 1:
            # Different lengths would mean the days do not line up between assets.
            raise ValueError("Every ticker needs the same number of prices, on the same days")

        count = lengths.pop()
        if not MIN_PRICES <= count <= MAX_PRICES:
            raise ValueError(f"Send between {MIN_PRICES} and {MAX_PRICES} prices per ticker")

        if any(price <= 0 for series in self.prices.values() for price in series):
            # A price of 0 would make the next return a division by zero.
            raise ValueError("Every price must be above 0")
        return self


class PortfolioMetrics(BaseModel):
    """Risk and return measures for the whole portfolio. Losses are positive numbers.

    A value is null (None) when there is nothing to measure, for example a
    Sharpe ratio for prices that never move.
    """

    annual_volatility: float | None
    var_1d: float | None
    cvar_1d: float | None
    parametric_var_1d: float | None
    max_drawdown: float | None
    annualised_return: float | None
    sharpe_ratio: float | None
    sortino_ratio: float | None


class AssetMetrics(BaseModel):
    """The main risk measures for one asset on its own."""

    annual_volatility: float | None
    var_1d: float | None
    max_drawdown: float | None


class RiskResponse(BaseModel):
    """Everything the API sends back for one portfolio."""

    risk_score: float = Field(description="0 is safest, 100 is riskiest.")
    risk_level: str
    sub_scores: dict[str, float]
    portfolio: PortfolioMetrics
    assets: dict[str, AssetMetrics]
    correlation: dict[str, dict[str, float | None]]
    days_analysed: int
    confidence: float
    notice: str = "Analytics only. Not investment advice or a recommendation to buy or sell."
