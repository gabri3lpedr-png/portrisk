"""Make one real paid call to the portrisk API, acting as an AI agent would.

It sends a small made-up portfolio to POST /v1/risk, pays the price in test
USDC from a throwaway wallet, and prints the result and the payment receipt.

Run it from the project folder:
    pip install "x402[httpx,evm]"
    python scripts/pay_test.py

The throwaway wallet's private key is read from the file .test-wallet-key
(never committed to git) or from the TEST_WALLET_KEY environment variable.
Only ever use a test-network wallet here, never one holding real money.
"""

import asyncio
import base64
import json
import os
from pathlib import Path

import numpy as np
from eth_account import Account
from x402 import x402Client
from x402.http.clients import x402HttpxClient
from x402.mechanisms.evm import EthAccountSigner
from x402.mechanisms.evm.exact import ExactEvmScheme

API_URL = os.environ.get("API_URL", "https://portrisk-production.up.railway.app")
KEY_FILE = Path(".test-wallet-key")


def load_key() -> str:
    """Find the throwaway wallet's private key.

    Formula: none. The environment variable wins over the file.

    Returns:
        The private key as a hex string.

    Raises:
        SystemExit: If no key is found, with a message saying where to put it.

    Example:
        A file .test-wallet-key containing "0xabc..." returns "0xabc...".
    """
    key = os.environ.get("TEST_WALLET_KEY", "").strip()
    if not key and KEY_FILE.exists():
        key = KEY_FILE.read_text().strip()
    if not key:
        raise SystemExit(f"No test wallet key: put it in {KEY_FILE} or TEST_WALLET_KEY")
    return key


def sample_request() -> dict:
    """Build a small made-up 60/40 portfolio, the kind of request an agent would send.

    Formula: prices grow by random daily returns, from a fixed seed.

    Returns:
        A request body for POST /v1/risk, with 252 days of prices.

    Example:
        {"prices": {"STOCK": [...], "BOND": [...]}, "weights": {"STOCK": 0.6, "BOND": 0.4}}
    """
    generator = np.random.default_rng(seed=42)
    stock = 100 * np.cumprod(1 + generator.normal(0.0005, 0.018, 252))
    bond = 50 * np.cumprod(1 + generator.normal(0.0001, 0.006, 252))
    prices = {"STOCK": stock.round(2).tolist(), "BOND": bond.round(2).tolist()}
    return {"prices": prices, "weights": {"STOCK": 0.6, "BOND": 0.4}}


def print_receipt(header: str | None) -> None:
    """Show the payment receipt the server sends back after settling.

    Formula: none. The receipt is base64-encoded JSON.

    Parameters:
        header: The PAYMENT-RESPONSE header, or None if there was none.

    Example:
        Prints the transaction hash, which can be looked up on sepolia.basescan.org.
    """
    if header is None:
        print("No payment receipt in the response.")
        return
    receipt = json.loads(base64.b64decode(header))
    print("Payment receipt:", json.dumps(receipt, indent=2))
    if receipt.get("transaction"):
        print(f"See it on the blockchain: https://sepolia.basescan.org/tx/{receipt['transaction']}")


async def main() -> None:
    """Pay for one call to the API and print what comes back."""
    account = Account.from_key(load_key())
    print(f"Paying from test wallet {account.address}")

    client = x402Client()
    client.register("eip155:*", ExactEvmScheme(signer=EthAccountSigner(account)))

    # The client sends the request, gets a 402 with the price, signs a payment
    # and sends the request again, all inside this one call.
    async with x402HttpxClient(client, timeout=60) as http:
        response = await http.post(f"{API_URL}/v1/risk", json=sample_request())

    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"Risk Score: {result['risk_score']} ({result['risk_level']})")
    else:
        print(response.text[:1000])
    print_receipt(response.headers.get("PAYMENT-RESPONSE"))


if __name__ == "__main__":
    asyncio.run(main())
