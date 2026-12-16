"""Tests for the MCP server. No network: prices and the API are never reached."""

import asyncio

import pytest

# The MCP server needs extra packages (pip install -e ".[mcp]"). Without them, skip.
pytest.importorskip("mcp")
pytest.importorskip("x402")

import portrisk_mcp.server as server


def test_max_price_defaults_to_10_cents(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PORTRISK_MAX_PRICE", raising=False)

    assert server.max_price_units() == 100_000  # $0.10, as USDC has 6 decimal places


def test_max_price_reads_the_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PORTRISK_MAX_PRICE", "0.05")

    assert server.max_price_units() == 50_000


def test_missing_wallet_key_gives_a_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a key, the tool must say what to fix instead of crashing."""
    monkeypatch.delenv("PORTRISK_WALLET_KEY", raising=False)
    fake_prices = {"AAPL": [100.0 + day for day in range(60)]}
    monkeypatch.setattr(server, "fetch_prices", lambda tickers, years: fake_prices)

    message = asyncio.run(server.portfolio_risk({"AAPL": 1.0}))

    assert "PORTRISK_WALLET_KEY is not set" in message


def test_tool_is_listed_for_agents() -> None:
    tools = asyncio.run(server.server.list_tools())

    assert [tool.name for tool in tools] == ["portfolio_risk"]
