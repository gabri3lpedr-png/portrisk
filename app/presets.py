"""Ready-made portfolios for the dashboard. To add one, add an entry to PRESETS."""

import pandas as pd

DEFAULT_PRESET = "Diversified sample (default)"

# Shown when the user has changed the table, so it has no weights of its own.
CUSTOM = "Custom"
CUSTOM_DESCRIPTION = "Your own tickers and weights."

# "badge" is the last part of a class name in style.css, which sets the colour.
PRESETS = {
    DEFAULT_PRESET: {
        "description": "A broad mix of tech, banks, energy, gold and bonds.",
        "badge": "default",
        "weights": {
            "AAPL": 0.20,
            "MSFT": 0.20,
            "NVDA": 0.15,
            "JPM": 0.15,
            "XOM": 0.10,
            "GLD": 0.10,
            "TLT": 0.10,
        },
    },
    "Energy transition": {
        "description": (
            "Clean energy, renewables utilities and the materials the transition needs: "
            "lithium, copper and uranium."
        ),
        "badge": "energy",
        "weights": {
            "ICLN": 0.20,
            "NEE": 0.20,
            "FSLR": 0.15,
            "BEP": 0.10,
            "URA": 0.10,
            "LIT": 0.10,
            "FCX": 0.10,
            "ENPH": 0.05,
        },
    },
}


def preset_table(name: str) -> pd.DataFrame:
    """Turn a preset into the table shown in the sidebar.

    Formula: none.

    Parameters:
        name: A name from PRESETS.

    Returns:
        One row per holding, with columns "Ticker" and "Weight".

    Example:
        The first row of preset_table("Energy transition") is ICLN with 0.20.
    """
    weights = PRESETS[name]["weights"]
    return pd.DataFrame({"Ticker": list(weights.keys()), "Weight": list(weights.values())})
