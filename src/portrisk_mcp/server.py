"""An MCP server with one tool, portfolio_risk, that calls the paid portrisk API.

MCP (Model Context Protocol) is how apps like Claude Desktop, Claude Code and
Cursor plug in extra tools. This server runs on the USER's computer:
1. The agent asks for a portfolio's risk, giving only tickers and weights.
2. This server downloads the prices from Yahoo Finance on the user's machine.
   The user fetches their own data; the API never resells it.
3. It sends the prices to the portrisk API and pays the price in USDC from
   the user's wallet, using x402.
4. It hands the results back to the agent.

Settings (environment variables, set in the app's MCP config):
    PORTRISK_WALLET_KEY  Private key of the wallet that pays. Required.
                         Use a separate wallet holding only a few dollars.
    PORTRISK_API_URL     Defaults to the live API on Railway.
    PORTRISK_MAX_PRICE   Most it will pay per call, in USD. Defaults to 0.10.
"""

import base64
import json
import os
from datetime import date, timedelta
from pathlib import Path

from eth_account import Account
from mcp.server.mcpserver import MCPServer
from x402 import x402Client
from x402.client_base import max_amount
from x402.http.clients import PaymentError, x402HttpxClient
from x402.mechanisms.evm import EthAccountSigner
from x402.mechanisms.evm.exact import ExactEvmScheme

from portrisk.data import load_prices

API_URL = os.environ.get("PORTRISK_API_URL", "https://portrisk-production.up.railway.app")
CACHE_DIR = Path.home() / ".portrisk" / "cache"
# The API accepts at most this many prices per ticker (about 10 years).
MAX_PRICES = 2520

server = MCPServer("portrisk")


def max_price_units() -> int:
    """Read the spending cap and turn it into USDC's smallest unit.

    Formula: dollars x 1,000,000, because USDC has 6 decimal places.

    Returns:
        The cap in USDC units. A payment request above it is refused.

    Example:
        PORTRISK_MAX_PRICE=0.10 -> 100000
    """
    dollars = float(os.environ.get("PORTRISK_MAX_PRICE", "0.10"))
    return int(round(dollars * 1_000_000))


def payment_client() -> x402Client:
    """Set up the wallet that pays for each call, with a spending cap.

    Formula: none.

    Returns:
        An x402Client that signs USDC payments from PORTRISK_WALLET_KEY.

    Raises:
        RuntimeError: If no wallet key is set, with a message saying how to set one.

    Example:
        payment_client() with PORTRISK_WALLET_KEY=0xabc... set.
    """
    key = os.environ.get("PORTRISK_WALLET_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "PORTRISK_WALLET_KEY is not set. Add it to this server's env in your MCP config."
        )
    client = x402Client()
    client.register("eip155:*", ExactEvmScheme(signer=EthAccountSigner(Account.from_key(key))))
    # Without this cap, a server could ask for any amount and the wallet would pay it.
    client.register_policy(max_amount(max_price_units()))
    return client


def fetch_prices(tickers: list[str], years: int) -> dict[str, list[float]]:
    """Download daily closing prices for the tickers, on the user's own computer.

    Formula: the last `years` x 365 calendar days, rows with any gap dropped.

    Parameters:
        tickers: Ticker symbols, e.g. ["AAPL", "TLT"].
        years: How many years of history to use.

    Returns:
        {ticker: [prices, oldest first]}, all the same length, at most 2,520 each.

    Example:
        fetch_prices(["AAPL"], 1) -> {"AAPL": [about 250 prices]}
    """
    end = date.today() + timedelta(days=1)  # yfinance leaves out the end date
    start = end - timedelta(days=365 * years)
    prices = load_prices(tickers, start.isoformat(), end.isoformat(), CACHE_DIR)
    # The API needs every ticker to have a price on every day.
    prices = prices.dropna().tail(MAX_PRICES)
    return {ticker: prices[ticker].round(4).tolist() for ticker in tickers}


@server.tool()
async def portfolio_risk(
    weights: dict[str, float],
    years: int = 3,
    risk_free_rate: float = 0.04,
    confidence: float = 0.95,
) -> str:
    """Analyse the risk of a stock or ETF portfolio. Costs a small USDC fee per call.

    Returns annual volatility, 1-day VaR and CVaR, maximum drawdown, annualised
    return, Sharpe and Sortino ratios, per-asset figures, a correlation table and
    a 0-100 Risk Score (0 safest). Analytics only, not investment advice.

    Args:
        weights: Ticker -> share of the portfolio, summing to 1. Yahoo Finance tickers,
            e.g. {"AAPL": 0.5, "MSFT": 0.3, "TLT": 0.2}.
        years: Years of daily price history to analyse, 1 to 10. Default 3.
        risk_free_rate: Annual return on cash, e.g. 0.04. Used for Sharpe and Sortino.
        confidence: Confidence level for VaR and CVaR, e.g. 0.95.
    """
    years = max(1, min(years, 10))
    body = {
        "prices": fetch_prices(list(weights), years),
        "weights": weights,
        "risk_free_rate": risk_free_rate,
        "confidence": confidence,
    }
    try:
        async with x402HttpxClient(payment_client(), timeout=60) as http:
            response = await http.post(f"{API_URL}/v1/risk", json=body)
    except RuntimeError as error:
        # Returned as text, not raised, so the agent can tell the user what to fix.
        return str(error)
    except PaymentError:
        cap = os.environ.get("PORTRISK_MAX_PRICE", "0.10")
        return f"Payment not made: the price is above your PORTRISK_MAX_PRICE cap of ${cap}."

    if response.status_code != 200:
        # Pass the API's own message back, so the agent can fix its request.
        return f"portrisk API error {response.status_code}: {response.text[:800]}"
    result = response.json()
    receipt = response.headers.get("PAYMENT-RESPONSE")
    # The receipt arrives base64-encoded; decoded, it holds the transaction hash.
    result["payment_receipt"] = json.loads(base64.b64decode(receipt)) if receipt else None
    return json.dumps(result, indent=1)


def main() -> None:
    """Start the server. Apps talk to it through standard input and output ("stdio")."""
    server.run()


if __name__ == "__main__":
    main()
