"""Tests for the preset portfolios. Made-up prices replace the download, so no network is used."""

import pytest
from streamlit.testing.v1 import AppTest

from portrisk.data import validate_weights
from presets import CUSTOM, DEFAULT_PRESET, PRESETS, preset_table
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


def test_custom_keeps_the_holdings_that_were_there(app: AppTest) -> None:  # noqa: F811
    """Custom is a starting point for edits, so it must not empty or reset the table."""
    app.radio[0].set_value("Energy transition").run()
    app.radio[0].set_value(CUSTOM).run()

    assert list(app.dataframe[0].value["Ticker"]) == list(PRESETS["Energy transition"]["weights"])
    assert "preset-custom" in page_text(app)


def test_reset_returns_to_the_default_preset(app: AppTest) -> None:  # noqa: F811
    """One click must undo both the choice of preset and any edits."""
    app.radio[0].set_value("Energy transition").run()
    app.button[0].click().run()

    assert app.radio[0].value == DEFAULT_PRESET
    assert list(app.dataframe[0].value["Ticker"]) == list(PRESETS[DEFAULT_PRESET]["weights"])


def page_text(page: AppTest) -> str:
    """Join every piece of text on the page, so one can be searched for."""
    return " ".join(element.value for element in page.markdown)
