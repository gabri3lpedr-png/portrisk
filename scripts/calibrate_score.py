"""Check the Risk Score on portfolios whose order of risk is already known.

Run from the project folder: python scripts/calibrate_score.py
It downloads prices, prints a table, and saves it to docs/calibration.md.
"""

from pathlib import Path

import pandas as pd

from portrisk.data import load_prices
from portrisk.performance import sharpe_ratio
from portrisk.returns import portfolio_returns, simple_returns
from portrisk.risk import historical_var, max_drawdown, volatility
from portrisk.score import risk_score, sub_scores

# Fixed dates, so that running this again gives the same table.
START = "2023-12-12"
END = "2026-12-12"
RISK_FREE = 0.04
OUTPUT = Path("docs/calibration.md")

DEFAULT_PORTFOLIO = {
    "AAPL": 0.20,
    "MSFT": 0.20,
    "NVDA": 0.15,
    "JPM": 0.15,
    "XOM": 0.10,
    "GLD": 0.10,
    "TLT": 0.10,
}

# Listed from the safest to the riskiest. The scores must come out in this order.
REFERENCES = {
    "60/40 (SPY, AGG)": {"SPY": 0.60, "AGG": 0.40},
    "S&P 500 (SPY)": {"SPY": 1.0},
    "Single tech stock (NVDA)": {"NVDA": 1.0},
    "Bitcoin (BTC-USD)": {"BTC-USD": 1.0},
}


def load_daily_returns(tickers: list[str], trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """Load daily returns, measured only on the stock market's trading days.

    Formula: simple returns of the prices on trading_days.

    Parameters:
        tickers: Ticker symbols to load.
        trading_days: The dates to keep.

    Returns:
        Simple returns, one column per ticker.

    Example:
        Bitcoin's return for a Monday covers Friday's close to Monday's close.
    """
    prices = load_prices(tickers, START, END)

    # Bitcoin also trades at weekends. Dropping those prices BEFORE calculating
    # returns keeps the weekend's move inside Monday's return, and keeps the
    # number of days per year at 252.
    return simple_returns(prices.reindex(trading_days))


def build_reference_returns() -> dict[str, pd.Series]:
    """Build the daily returns of every portfolio to be scored.

    Formula: portfolio_returns for each one. Cash earns the daily risk-free
    rate, (1 + rf) ^ (1 / 252) - 1, on every day.

    Returns:
        Maps each portfolio's name to its daily returns, safest first, with
        the default portfolio last.

    Example:
        build_reference_returns()["S&P 500 (SPY)"] holds SPY's daily returns.
    """
    trading_days = load_prices(["SPY"], START, END).index

    daily_cash = (1 + RISK_FREE) ** (1 / 252) - 1
    all_returns = {"Cash": pd.Series(daily_cash, index=trading_days[1:])}

    portfolios = REFERENCES | {"Default portfolio": DEFAULT_PORTFOLIO}
    for name, weights in portfolios.items():
        asset_returns = load_daily_returns(list(weights), trading_days)
        all_returns[name] = portfolio_returns(asset_returns, weights)
    return all_returns


def metrics_table(all_returns: dict[str, pd.Series]) -> pd.DataFrame:
    """List the four raw metrics for each portfolio.

    Formula: none new. Each column applies one library function.

    Parameters:
        all_returns: Maps each portfolio's name to its daily returns.

    Returns:
        A table of text, one row per portfolio, ready to print.

    Example:
        A volatility of 0.1606 is shown as "16.06%".
    """
    rows = {}
    for name, returns in all_returns.items():
        rows[name] = {
            "Volatility": f"{volatility(returns):.2%}",
            "VaR 95% (1 day)": f"{historical_var(returns):.2%}",
            "Maximum drawdown": f"{max_drawdown(returns):.2%}",
            "Sharpe ratio": f"{sharpe_ratio(returns, RISK_FREE):.2f}",
        }
    return pd.DataFrame(rows).T


def scores_table(all_returns: dict[str, pd.Series]) -> pd.DataFrame:
    """List the four sub-scores and the Risk Score for each portfolio.

    Formula: sub_scores and risk_score from portrisk.score.

    Parameters:
        all_returns: Maps each portfolio's name to its daily returns.

    Returns:
        A table of numbers, one row per portfolio.

    Example:
        scores_table(all_returns).loc["Cash", "Risk Score"] is 0.
    """
    rows = {}
    for name, returns in all_returns.items():
        row = sub_scores(returns, RISK_FREE)
        row["Risk Score"] = risk_score(returns, RISK_FREE)
        rows[name] = row
    return pd.DataFrame(rows).T


def to_markdown(table: pd.DataFrame) -> str:
    """Write a table in Markdown format.

    Formula: none. One line per row, with | between the cells.

    Parameters:
        table: A table whose cells are already text.

    Returns:
        The Markdown text.

    Example:
        A table with one column "A" starts with the line "| Portfolio | A |".
    """
    lines = [
        "| Portfolio | " + " | ".join(table.columns) + " |",
        "|---" * (len(table.columns) + 1) + "|",
    ]
    for name, row in table.iterrows():
        lines.append(f"| {name} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> None:
    """Score every portfolio, check the order, then print and save the tables.

    Formula: none.

    Raises:
        ValueError: If the reference portfolios do not rank from safest to riskiest.

    Example:
        python scripts/calibrate_score.py
    """
    all_returns = build_reference_returns()
    scores = scores_table(all_returns)

    # The default portfolio has no known place in the order, so it is left out here.
    totals = scores["Risk Score"].drop("Default portfolio")
    ranked = totals.is_monotonic_increasing and totals.is_unique

    days = all_returns["S&P 500 (SPY)"].index
    report = "\n".join(
        [
            "# Risk Score calibration",
            "",
            f"{len(days)} daily returns, {days[0]:%d %b %Y} to {days[-1]:%d %b %Y}. "
            f"Risk-free rate {RISK_FREE:.0%}. Made by `scripts/calibrate_score.py`.",
            "",
            "## Scores (0 = safest, 100 = riskiest)",
            "",
            to_markdown(scores.map("{:.1f}".format)),
            "",
            f"Reference portfolios in the expected order: **{'yes' if ranked else 'NO'}**",
            "",
            "## The metrics behind them",
            "",
            to_markdown(metrics_table(all_returns)),
            "",
        ]
    )
    print(report)
    if not ranked:
        raise ValueError("The scores are in the wrong order. Adjust the anchors in score.py.")
    OUTPUT.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
