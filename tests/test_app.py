"""Tests for the dashboard. Made-up prices replace the download, so no network is used."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from streamlit_app import build_excel, clean_ticker, read_portfolio

APP = Path(__file__).parent.parent / "app" / "streamlit_app.py"


def fake_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Make up a random but repeatable price history for each ticker."""
    dates = pd.bdate_range(start, end)
    generator = np.random.default_rng(seed=1)
    daily_returns = generator.normal(0.0005, 0.01, size=(len(dates), len(tickers)))
    return pd.DataFrame(100 * (1 + daily_returns).cumprod(axis=0), index=dates, columns=tickers)


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> AppTest:
    """The dashboard, loaded with made-up prices."""
    monkeypatch.setattr("portrisk.data.load_prices", fake_prices)
    st.cache_data.clear()
    return AppTest.from_file(str(APP), default_timeout=60).run()


def test_the_page_shows_every_part(app: AppTest) -> None:
    """Seven charts, four tiles and no error message."""
    assert not app.exception
    assert not app.error
    assert len(app.metric) == 4
    assert len(app.get("plotly_chart")) == 7


def test_changing_the_confidence_changes_the_var(app: AppTest) -> None:
    """A 99% VaR looks at worse days than a 95% VaR, so it must be a larger loss."""
    before = float(app.metric[1].value.rstrip("%"))

    app.selectbox[1].select(99).run()

    assert app.metric[1].label == "VaR 99% (1 day)"
    assert float(app.metric[1].value.rstrip("%")) > before


def test_a_bad_benchmark_shows_a_message_instead_of_crashing(app: AppTest) -> None:
    """The user must see what to fix, not a Python error."""
    app.text_input[0].input("../secret").run()

    assert not app.exception
    assert "not a valid ticker" in app.error[0].value


def test_a_benchmark_that_is_also_a_holding_works(app: AppTest) -> None:
    """Comparing with a stock that is in the portfolio must not download or draw it twice."""
    app.text_input[0].input("AAPL").run()

    assert not app.exception
    assert not app.error


@pytest.mark.parametrize(
    ("typed", "expected"), [(" aapl ", "AAPL"), ("btc-usd", "BTC-USD"), ("^gspc", "^GSPC")]
)
def test_clean_ticker_tidies(typed: str, expected: str) -> None:
    """Spaces and small letters are harmless, so they are fixed rather than rejected."""
    assert clean_ticker(typed) == expected


@pytest.mark.parametrize("typed", ["", "../x", "A B", "=SUM(A1)", "A/B"])
def test_clean_ticker_rejects_anything_else(typed: str) -> None:
    """These could reach other files, or run as a formula in the Excel download."""
    with pytest.raises(ValueError):
        clean_ticker(typed)


def test_read_portfolio_skips_empty_rows() -> None:
    """The editable table adds an empty row when the user clicks below it."""
    table = pd.DataFrame({"Ticker": ["aapl", "MSFT", None], "Weight": [0.6, 0.4, None]})

    assert read_portfolio(table) == {"AAPL": 0.6, "MSFT": 0.4}


@pytest.mark.parametrize(
    ("tickers", "weights"),
    [
        (["AAPL", "aapl"], [0.5, 0.5]),
        (["AAPL", None], [0.5, 0.5]),
        (["AAPL", "MSFT"], [0.5, 0.4]),
        (["AAPL", "MSFT"], [1.0, None]),
        ([], []),
    ],
)
def test_read_portfolio_rejects_bad_tables(tickers: list, weights: list) -> None:
    """A repeat, a missing ticker, a wrong total, a missing weight, and an empty table."""
    with pytest.raises(ValueError):
        read_portfolio(pd.DataFrame({"Ticker": tickers, "Weight": weights}))


def test_build_excel_can_be_read_back() -> None:
    """The file must hold one sheet per table, with the same numbers."""
    file = build_excel({"Metrics": pd.Series({"Volatility": 0.15}, name="Value")})

    result = pd.read_excel(
        BytesIO(file), sheet_name="Metrics", index_col=0, engine="openpyxl"
    )

    assert result.loc["Volatility", "Value"] == pytest.approx(0.15)
