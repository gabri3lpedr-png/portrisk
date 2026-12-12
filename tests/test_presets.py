"""Tests for the preset portfolios. Made-up prices replace the download, so no network is used."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from portrisk.data import validate_weights
from presets import CUSTOM, DEFAULT_PRESET, PRESETS, preset_table
from streamlit_app import describe_next_step
from test_app import app  # noqa: F401 - pytest finds the fixture by its name

# The default portfolio as it was before presets existed, written as a CSV file.
ORIGINAL_PORTFOLIO = (
    b"Ticker,Weight\n"
    b"AAPL,0.2\nMSFT,0.2\nNVDA,0.15\nJPM,0.15\nXOM,0.1\nGLD,0.1\nTLT,0.1\n"
)


@pytest.mark.parametrize("name", PRESETS)
def test_every_preset_has_valid_weights(name: str) -> None:
    """validate_weights raises an error if the weights do not add up to 1."""
    validate_weights(PRESETS[name]["weights"])


def test_the_default_preset_is_the_original_portfolio() -> None:
    """Compared byte for byte, so a change of order or weight would be caught too."""
    table = preset_table(DEFAULT_PRESET)

    assert table.to_csv(index=False, lineterminator="\n").encode() == ORIGINAL_PORTFOLIO


def test_the_app_opens_on_the_default_preset(app: AppTest) -> None:  # noqa: F811
    """A visitor who touches nothing must see the original portfolio."""
    assert app.radio[0].value == DEFAULT_PRESET
    assert DEFAULT_PRESET in page_text(app)


def test_choosing_a_preset_changes_the_holdings(app: AppTest) -> None:  # noqa: F811
    """The table, the badge and the results must all follow the selector."""
    app.radio[0].set_value("Energy transition").run()

    assert not app.exception
    assert list(app.dataframe[0].value["Ticker"]) == list(PRESETS["Energy transition"]["weights"])
    assert "preset-energy" in page_text(app)


def test_choosing_custom_empties_the_table(app: AppTest) -> None:  # noqa: F811
    """Custom starts from nothing, with a prompt instead of charts or an error."""
    app.radio[0].set_value(CUSTOM).run()

    assert not app.exception
    assert not app.error
    assert len(app.dataframe[0].value) == 3
    assert app.dataframe[0].value.isna().all(axis=None)
    assert len(app.get("plotly_chart")) == 0
    assert "Custom portfolio" in page_text(app)
    assert "Start by typing a ticker" in page_text(app)


def test_editing_a_preset_keeps_the_holdings(app: AppTest) -> None:  # noqa: F811
    """The test tool cannot type in the table, so it does what mark_as_custom does."""
    app.radio[0].set_value("Energy transition").run()
    app.session_state["preset"] = CUSTOM
    app.run()

    assert list(app.dataframe[0].value["Ticker"]) == list(PRESETS["Energy transition"]["weights"])
    assert len(app.get("plotly_chart")) == 7
    assert "Custom portfolio" in page_text(app)


@pytest.mark.parametrize(
    ("tickers", "weights", "expected"),
    [
        ([None, None], [None, None], "Start by typing"),
        (["AAPL", None], [None, None], "both a ticker and a weight"),
        (["AAPL", "MSFT"], [0.5, 0.4], "90.0% so far"),
        (["AAPL", "NOPE"], [0.5, 0.5], "the original error"),
    ],
)
def test_the_prompt_names_the_next_step(tickers: list, weights: list, expected: str) -> None:
    """Empty, half filled, wrong total, and a complete table with another problem."""
    table = pd.DataFrame({"Ticker": tickers, "Weight": weights})

    assert expected in describe_next_step(table, "the original error")


def test_reset_returns_to_the_default_preset(app: AppTest) -> None:  # noqa: F811
    """One click must undo both the choice of preset and any edits."""
    app.radio[0].set_value("Energy transition").run()
    app.button[0].click().run()

    assert app.radio[0].value == DEFAULT_PRESET
    assert list(app.dataframe[0].value["Ticker"]) == list(PRESETS[DEFAULT_PRESET]["weights"])


def page_text(page: AppTest) -> str:
    """Join every piece of text on the page, so one can be searched for."""
    return " ".join(element.value for element in page.markdown)
