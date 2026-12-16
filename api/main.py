"""The web app: free information pages plus one paid endpoint, POST /v1/risk.

Run it on a laptop (free, no paywall):
    uvicorn api.main:app --reload
Then open http://127.0.0.1:8000/docs to try it in the browser.
"""

import os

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

# The address agents and directories use to reach the API.
PUBLIC_URL = os.environ.get("PUBLIC_URL", "https://portrisk-production.up.railway.app")
GUIDANCE = (
    "Use POST /v1/risk to measure a portfolio's risk. Send JSON with 'prices' "
    "(ticker -> daily closing prices, oldest first, 30 to 2520 per ticker, same length "
    "for all) and 'weights' (ticker -> share, summing to 1). Optional: 'risk_free_rate', "
    "'confidence'. Returns volatility, VaR, CVaR, max drawdown, Sharpe, Sortino, "
    "correlations and a 0-100 Risk Score. Analytics only, not investment advice."
)

if settings is not None:
    # The middleware sits in front of every request. It lets free routes
    # through, and answers 402 on /v1/risk until a valid payment is attached.
    from x402.http.middleware.fastapi import payment_middleware

    paywall = payment_middleware(build_routes(settings), build_server(settings))

    @app.middleware("http")
    async def x402_paywall(request: Request, call_next):  # type: ignore[no-untyped-def]
        """Pass each request through the x402 paywall before it reaches an endpoint."""
        return await paywall(request, call_next)


def usd_amount(price: str) -> str:
    """Turn a price like "$0.05" into the decimal text directories expect.

    Formula: strip the "$", then write the number with 6 decimal places.

    Parameters:
        price: The price as set in PRICE_PER_CALL, e.g. "$0.05".

    Returns:
        The same price as text, e.g. "0.050000".

    Example:
        >>> usd_amount("$0.05")
        '0.050000'
    """
    return f"{float(price.lstrip('$')):.6f}"


def discovery_openapi() -> dict:
    """Build the OpenAPI document, plus the payment details x402 directories read.

    Formula: FastAPI's own document, with three additions: guidance for agents,
    the price on the paid operation (x-payment-info), and its 402 response.

    Returns:
        The OpenAPI document as a dictionary, served at /openapi.json.

    Example:
        GET /openapi.json -> {..., "paths": {"/v1/risk": {"post": {"x-payment-info": ...}}}}
    """
    if app.openapi_schema:
        return app.openapi_schema  # built once, then reused

    from fastapi.openapi.utils import get_openapi

    schema = get_openapi(title=app.title, version=app.version, description=app.description, routes=app.routes)
    schema["info"]["x-guidance"] = GUIDANCE
    schema["servers"] = [{"url": PUBLIC_URL}]

    operation = schema["paths"]["/v1/risk"]["post"]
    operation["responses"]["402"] = {"description": "Payment Required"}
    if settings is not None:
        # Directories read this to list the price without having to pay first.
        operation["x-payment-info"] = {
            "price": {"mode": "fixed", "currency": "USD", "amount": usd_amount(settings.price)},
            "protocols": [{"x402": {}}],
        }

    app.openapi_schema = schema
    return schema


app.openapi = discovery_openapi  # type: ignore[method-assign]


@app.get("/.well-known/x402", include_in_schema=False)
def well_known_x402() -> dict:
    """Free: list the paid endpoints, in the format x402 directories look for.

    Returns:
        {"version": 1, "resources": [the paid endpoint's full URL]}

    Example:
        GET /.well-known/x402 -> {"version": 1, "resources": [".../v1/risk"]}
    """
    return {"version": 1, "resources": [f"{PUBLIC_URL}/v1/risk"]}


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
