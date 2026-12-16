"""Tests for the API. They never touch the network: the payment service is faked."""

import base64
import importlib
import json

import numpy as np
import pytest

# The API needs extra packages (pip install -r api/requirements.txt). Without them,
# skip these tests instead of breaking the library's own test run.
pytest.importorskip("fastapi")
pytest.importorskip("x402")

from fastapi.testclient import TestClient
from x402.schemas import SupportedKind, SupportedResponse

import api.main
import api.payments
from api.analysis import clean_number

WALLET = "0x" + "a" * 40


def make_prices(days: int = 60) -> dict[str, list[float]]:
    """Two made-up assets. The fixed seed gives the same prices every run."""
    generator = np.random.default_rng(seed=7)
    stock = 100 * np.cumprod(1 + generator.normal(0.0005, 0.02, days))
    bond = 50 * np.cumprod(1 + generator.normal(0.0001, 0.005, days))
    return {"STOCK": stock.tolist(), "BOND": bond.tolist()}


def make_body(**changes: object) -> dict:
    """A valid request, with any field swapped out for a test."""
    body = {"prices": make_prices(), "weights": {"STOCK": 0.6, "BOND": 0.4}}
    body.update(changes)
    return body


@pytest.fixture
def free_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """The API with payments switched off, as on a laptop."""
    monkeypatch.delenv("PAY_TO_ADDRESS", raising=False)
    importlib.reload(api.main)
    return TestClient(api.main.app)


class FakeFacilitator:
    """Stands in for the real facilitator, so the tests need no internet."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def get_supported(self) -> SupportedResponse:
        kind = SupportedKind(x402_version=2, scheme="exact", network=api.payments.TESTNET)
        return SupportedResponse(kinds=[kind])


@pytest.fixture
def paid_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """The API with the paywall on, using the fake facilitator."""
    monkeypatch.setenv("PAY_TO_ADDRESS", WALLET)
    monkeypatch.setattr(api.payments, "HTTPFacilitatorClient", FakeFacilitator)
    importlib.reload(api.main)
    yield TestClient(api.main.app)
    # Put the module back to free mode so other tests are not affected.
    monkeypatch.delenv("PAY_TO_ADDRESS")
    importlib.reload(api.main)


def test_clean_number_turns_nan_into_none() -> None:
    """JSON cannot hold NaN, so it must become null."""
    assert clean_number(float("nan")) is None
    assert clean_number(0.123456789) == 0.123457


def test_risk_returns_a_score_between_0_and_100(free_client: TestClient) -> None:
    response = free_client.post("/v1/risk", json=make_body())

    assert response.status_code == 200
    result = response.json()
    assert 0 <= result["risk_score"] <= 100
    assert set(result["assets"]) == {"STOCK", "BOND"}
    assert result["days_analysed"] == 59  # 60 prices give 59 returns


def test_stock_is_riskier_than_bond(free_client: TestClient) -> None:
    """The made-up stock moves four times as much, so its volatility must be higher."""
    assets = free_client.post("/v1/risk", json=make_body()).json()["assets"]

    assert assets["STOCK"]["annual_volatility"] > assets["BOND"]["annual_volatility"]


def test_weights_must_sum_to_1(free_client: TestClient) -> None:
    response = free_client.post("/v1/risk", json=make_body(weights={"STOCK": 0.5, "BOND": 0.4}))

    assert response.status_code == 422
    assert "sum to 1" in response.text


def test_prices_must_have_equal_lengths(free_client: TestClient) -> None:
    prices = make_prices()
    prices["BOND"] = prices["BOND"][:-1]

    response = free_client.post("/v1/risk", json=make_body(prices=prices))

    assert response.status_code == 422


def test_too_few_prices_are_rejected(free_client: TestClient) -> None:
    prices = {name: series[:10] for name, series in make_prices().items()}

    response = free_client.post("/v1/risk", json=make_body(prices=prices))

    assert response.status_code == 422


def test_weight_without_prices_is_rejected(free_client: TestClient) -> None:
    response = free_client.post("/v1/risk", json=make_body(weights={"STOCK": 0.5, "GOLD": 0.5}))

    assert response.status_code == 422
    assert "GOLD" in response.text


def test_unpaid_call_gets_402_with_price(paid_client: TestClient) -> None:
    """Without a payment, the server must quote its terms instead of doing the work."""
    response = paid_client.post("/v1/risk", json=make_body())

    assert response.status_code == 402
    quote = json.loads(base64.b64decode(response.headers["PAYMENT-REQUIRED"]))
    offer = quote["accepts"][0]
    assert offer["payTo"] == WALLET
    assert offer["network"] == api.payments.TESTNET
    assert offer["amount"] == "50000"  # $0.05 in USDC, which has 6 decimal places


def test_free_pages_stay_free_with_paywall_on(paid_client: TestClient) -> None:
    assert paid_client.get("/health").status_code == 200
    assert paid_client.get("/").json()["price_per_call"] == "$0.05"


def test_bad_wallet_address_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAY_TO_ADDRESS", "my-wallet")

    with pytest.raises(ValueError):
        api.payments.load_settings()


def test_openapi_lists_the_price_for_directories(paid_client: TestClient) -> None:
    """x402 directories read the price from /openapi.json before paying anything."""
    schema = paid_client.get("/openapi.json").json()
    operation = schema["paths"]["/v1/risk"]["post"]

    assert operation["x-payment-info"]["price"]["amount"] == "0.050000"
    assert "402" in operation["responses"]
    assert "x-guidance" in schema["info"]


def test_well_known_lists_the_paid_endpoint(paid_client: TestClient) -> None:
    body = paid_client.get("/.well-known/x402").json()

    assert body["version"] == 1
    assert body["resources"][0].endswith("/v1/risk")
