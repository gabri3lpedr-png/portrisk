"""The web app: free information pages plus one paid endpoint, POST /v1/risk.

Run it on a laptop (free, no paywall):
    uvicorn api.main:app --reload
Then open http://127.0.0.1:8000/docs to try it in the browser.
"""

from fastapi import FastAPI, HTTPException, Request

from api.analysis import analyse
from api.payments import build_routes, build_server, load_settings
from api.schemas import RiskRequest, RiskResponse

app = FastAPI(
    title="portrisk API",
    version="0.1.0",
    description=(
        "Portfolio risk analytics for AI agents, paid per call with x402 (USDC). "
        "Send daily prices and weights; get volatility, VaR, CVaR, maximum drawdown, "
        "Sharpe, Sortino, correlations and a 0-100 Risk Score. "
        "Analytics only, not investment advice."
    ),
)

settings = load_settings()

if settings is not None:
    # The middleware sits in front of every request. It lets free routes
    # through, and answers 402 on /v1/risk until a valid payment is attached.
    from x402.http.middleware.fastapi import payment_middleware

    paywall = payment_middleware(build_routes(settings), build_server(settings))

    @app.middleware("http")
    async def x402_paywall(request: Request, call_next):  # type: ignore[no-untyped-def]
        """Pass each request through the x402 paywall before it reaches an endpoint."""
        return await paywall(request, call_next)


@app.get("/")
def home() -> dict:
    """Free: tell a visitor or an agent what this API does and what it costs.

    Returns:
        A short description, the price and the network.

    Example:
        GET / -> {"service": "portrisk API", "price_per_call": "$0.05", ...}
    """
    return {
        "service": "portrisk API",
        "what_it_does": "Portfolio risk analytics from prices you send. Analytics only.",
        "paid_endpoint": "POST /v1/risk",
        "price_per_call": settings.price if settings else "free (payments off)",
        "network": settings.network if settings else None,
        "docs": "/docs",
    }


@app.get("/health")
def health() -> dict:
    """Free: let Railway check that the server is running.

    Returns:
        {"status": "ok"}

    Example:
        GET /health -> {"status": "ok"}
    """
    return {"status": "ok"}


@app.post("/v1/risk", response_model=RiskResponse)
def risk(request: RiskRequest) -> RiskResponse:
    """Paid: analyse one portfolio and return its risk figures and Risk Score.

    Formula: see api.analysis.analyse.

    Parameters:
        request: Prices and weights, already checked by pydantic.

    Returns:
        A RiskResponse as JSON.

    Raises:
        HTTPException: 422 if the weights are invalid (for example, not summing to 1).

    Example:
        POST /v1/risk with prices and {"AAPL": 0.6, "TLT": 0.4}.
    """
    try:
        return analyse(request)
    except ValueError as error:
        # 422 means "your request was understood but cannot be processed",
        # which is what the client needs to know to fix it.
        raise HTTPException(status_code=422, detail=str(error)) from error
