"""The x402 paywall: makes the /v1/risk endpoint charge a small USDC payment per call.

How a paid call works:
1. An agent calls /v1/risk with no payment.
2. The server answers 402 Payment Required, with the price, network and wallet address.
3. The agent signs a USDC payment and sends the same request again with it attached.
4. A facilitator (a service run by the x402 ecosystem) checks the payment and settles it.
5. The server runs the analysis and returns the result.

Every setting comes from environment variables, so moving from the free test
network to real money is a change in Railway's settings, not in the code.
"""

import os
from dataclasses import dataclass

from x402 import x402ResourceServer
from x402.http import HTTPFacilitatorClient
from x402.mechanisms.evm.exact import ExactEvmServerScheme

# Base Sepolia: Coinbase's free test network. Its USDC has no value.
TESTNET = "eip155:84532"
# Base mainnet: real USDC.
MAINNET = "eip155:8453"
# Free facilitator for the test network. It needs no account or keys. The
# x402.org one was tried first, but its settlements kept failing in Dec 2026.
TESTNET_FACILITATOR = "https://facilitator.payai.network"


@dataclass
class PaymentSettings:
    """Everything the paywall needs to know, read from environment variables."""

    pay_to: str
    network: str
    price: str
    facilitator_url: str


def load_settings() -> PaymentSettings | None:
    """Read the paywall settings from environment variables.

    Formula: none. PAY_TO_ADDRESS is required; the others have test-network defaults.

    Returns:
        The settings, or None if PAY_TO_ADDRESS is not set. None means the
        API runs free, which is useful on a laptop while developing.

    Raises:
        ValueError: If the wallet address does not look like an address.

    Example:
        With PAY_TO_ADDRESS=0xAbC... and nothing else set, the API charges
        $0.05 per call on the Base Sepolia test network.
    """
    pay_to = os.environ.get("PAY_TO_ADDRESS", "").strip()
    if not pay_to:
        return None

    # An address is "0x" plus 40 hexadecimal characters. A typo here would
    # send every payment to an address nobody controls.
    if not (pay_to.startswith("0x") and len(pay_to) == 42):
        raise ValueError(f"PAY_TO_ADDRESS does not look like a wallet address: {pay_to}")

    return PaymentSettings(
        pay_to=pay_to,
        network=os.environ.get("X402_NETWORK", TESTNET),
        price=os.environ.get("PRICE_PER_CALL", "$0.05"),
        facilitator_url=os.environ.get("FACILITATOR_URL", TESTNET_FACILITATOR),
    )


def build_server(settings: PaymentSettings) -> x402ResourceServer:
    """Create the x402 server object that checks and settles payments.

    Formula: none. It connects the facilitator and the EVM payment scheme.

    Parameters:
        settings: From load_settings.

    Returns:
        An x402ResourceServer, ready for the FastAPI middleware.

    Example:
        build_server(load_settings()) on Railway, with PAY_TO_ADDRESS set.
    """
    facilitator = HTTPFacilitatorClient({"url": settings.facilitator_url})
    server = x402ResourceServer(facilitator)

    # "exact" means the buyer pays exactly the listed price. "eip155:*" covers
    # every EVM network, which includes Base and Base Sepolia.
    server.register("eip155:*", ExactEvmServerScheme())
    return server


def build_routes(settings: PaymentSettings) -> dict:
    """Say which endpoints cost money, how much, and where the money goes.

    Formula: none. A dictionary in the format the x402 middleware expects.

    Parameters:
        settings: From load_settings.

    Returns:
        The routes dictionary. Only POST /v1/risk is paid; everything else is free.

    Example:
        {"POST /v1/risk": {"accepts": {"price": "$0.05", ...}, ...}}
    """
    return {
        "POST /v1/risk": {
            "accepts": {
                "scheme": "exact",
                "payTo": settings.pay_to,
                "price": settings.price,
                "network": settings.network,
            },
            # Agents read these to decide whether the endpoint is worth paying for.
            "description": (
                "Portfolio risk analytics: volatility, VaR, CVaR, maximum drawdown, "
                "Sharpe, Sortino, correlations and a 0-100 Risk Score."
            ),
            "mime_type": "application/json",
        }
    }
