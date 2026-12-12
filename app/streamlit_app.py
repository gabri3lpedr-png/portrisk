"""portrisk dashboard. Run from the project folder: streamlit run app/streamlit_app.py

This file reads the user's choices and shows results. Every metric is
calculated by the portrisk library, not here.
"""

import re
from io import BytesIO

import charts
import pandas as pd
import streamlit as st

from portrisk.data import load_prices, validate_weights
from portrisk.matrices import correlation_matrix
from portrisk.performance import benchmark_comparison, sharpe_ratio, sortino_ratio
from portrisk.returns import cumulative_returns, portfolio_returns, simple_returns
from portrisk.risk import (
    drawdown,
    historical_cvar,
    historical_var,
    max_drawdown,
    rolling_volatility,
    volatility,
)
from portrisk.score import risk_level, risk_score, sub_scores

DEFAULT_PORTFOLIO = pd.DataFrame(
    {
        "Ticker": ["AAPL", "MSFT", "NVDA", "JPM", "XOM", "GLD", "TLT"],
        "Weight": [0.20, 0.20, 0.15, 0.15, 0.10, 0.10, 0.10],
    }
)

# With fewer days than this, the worst 5% is only one or two days.
MINIMUM_DAYS = 30


def clean_ticker(text: str) -> str:
    """Tidy a ticker typed by the user, and reject anything that is not one.

    Formula: none. Letters, digits and . - = are allowed, after an optional ^.

    Parameters:
        text: What the user typed, e.g. " aapl ".

    Returns:
        The ticker in capitals with no spaces around it.

    Raises:
        ValueError: If the text cannot be a ticker.

    Example:
        >>> clean_ticker(" aapl ")
        'AAPL'
    """
    ticker = text.strip().upper()

    # Tickers become part of a file name in the price cache. Without this check,
    # a "ticker" such as ../../x could reach files outside the cache folder.
    if not re.fullmatch(r"\^?[A-Z0-9][A-Z0-9.=-]{0,14}", ticker):
        raise ValueError(f"'{text}' is not a valid ticker")
    return ticker


def read_portfolio(table: pd.DataFrame) -> dict[str, float]:
    """Turn the editable table into checked portfolio weights.

    Formula: none. Empty rows are skipped.

    Parameters:
        table: The edited table, with columns "Ticker" and "Weight".

    Returns:
        Maps each ticker to its weight.

    Raises:
        ValueError: If a ticker is invalid or repeated, or the weights are invalid.

    Example:
        Rows ("aapl", 0.6) and ("MSFT", 0.4) give {"AAPL": 0.6, "MSFT": 0.4}.
    """
    weights = {}
    for row in table.dropna(how="all").itertuples():
        if pd.isna(row.Ticker):
            raise ValueError("Every weight needs a ticker next to it")
        ticker = clean_ticker(row.Ticker)
        # A dictionary keeps one value per ticker, so a repeat would be lost.
        if ticker in weights:
            raise ValueError(f"{ticker} is in the table twice. Combine the two rows.")
        weights[ticker] = row.Weight

    validate_weights(weights)
    return weights


@st.cache_data(ttl="6h", show_spinner="Downloading prices...")
def get_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Load prices, keeping only the days when every asset traded.

    Formula: none.

    Parameters:
        tickers: Ticker symbols to load.
        start: First date, as "YYYY-MM-DD".
        end: Day after the last date.

    Returns:
        Prices, one column per ticker, with no gaps.

    Raises:
        ValueError: If a ticker has no prices, or too few days are shared.

    Example:
        With AAPL and BTC-USD, weekends are dropped, because AAPL does not trade.
    """
    prices = load_prices(tickers, start, end).dropna()
    if len(prices) <= MINIMUM_DAYS:
        raise ValueError(
            f"These assets share only {len(prices)} days of prices in this period, "
            f"and more than {MINIMUM_DAYS} are needed"
        )
    return prices


def read_sidebar() -> dict:
    """Show the input controls and collect what the user chose.

    Formula: none.

    Returns:
        The raw choices. They are not checked yet.

    Example:
        Without any changes, read_sidebar()["benchmark"] is "SPY".
    """
    with st.sidebar:
        st.header("Portfolio")
        table = st.data_editor(
            DEFAULT_PORTFOLIO,
            num_rows="dynamic",
            hide_index=True,
            column_config={
                "Ticker": st.column_config.TextColumn(help="Yahoo Finance symbol, e.g. AAPL"),
                "Weight": st.column_config.NumberColumn(format="%.2f", help="0.20 means 20%"),
            },
        )
        st.caption(f"Weights add up to {table['Weight'].sum():.2f}. They must add up to 1.")

        st.header("Settings")
        return {
            "table": table,
            "benchmark": st.text_input("Benchmark", "SPY"),
            "years": st.selectbox("Lookback (years)", [1, 3, 5], index=1),
            "risk_free": st.number_input("Risk-free rate (% a year)", 0.0, 20.0, 4.0, 0.25) / 100,
            "confidence": st.selectbox("VaR confidence (%)", [90, 95, 99], index=1) / 100,
        }


def load_returns(choices: dict) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Check the user's choices and prepare the daily returns.

    Formula: simple_returns, then portfolio_returns.

    Parameters:
        choices: The output of read_sidebar.

    Returns:
        Three sets of daily returns: the assets, the portfolio and the benchmark.

    Raises:
        ValueError: If an input is invalid or prices cannot be loaded.

    Example:
        load_returns(choices)[1] holds the portfolio's daily returns.
    """
    weights = read_portfolio(choices["table"])
    benchmark = clean_ticker(choices["benchmark"])

    end = pd.Timestamp.today().normalize()
    start = end - pd.DateOffset(years=choices["years"])

    # dict.fromkeys removes a repeat, in case the benchmark is also a holding.
    tickers = list(dict.fromkeys([*weights, benchmark]))
    prices = get_prices(tickers, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))

    # A holiday can delay the first price by a few days. More than that means
    # an asset is too new for the chosen period.
    if prices.index[0] > start + pd.Timedelta(days=10):
        st.warning(
            f"At least one asset has no prices before {prices.index[0]:%d %b %Y}, "
            "so every result starts there."
        )

    returns = simple_returns(prices)
    return returns[list(weights)], portfolio_returns(returns, weights), returns[benchmark]


def calculate_metrics(portfolio: pd.Series, risk_free: float, confidence: float) -> pd.Series:
    """Collect the portfolio's headline numbers from the library.

    Formula: none new. Each row applies one library function.

    Parameters:
        portfolio: Daily portfolio returns.
        risk_free: Annual return on cash.
        confidence: Confidence level for VaR and CVaR.

    Returns:
        One number per metric.

    Example:
        calculate_metrics(portfolio, 0.04, 0.95)["Volatility"] is the annual volatility.
    """
    return pd.Series(
        {
            "Risk Score": risk_score(portfolio, risk_free),
            "Volatility": volatility(portfolio),
            "VaR": historical_var(portfolio, confidence),
            "CVaR": historical_cvar(portfolio, confidence),
            "Maximum drawdown": max_drawdown(portfolio),
            "Sharpe ratio": sharpe_ratio(portfolio, risk_free),
            "Sortino ratio": sortino_ratio(portfolio, risk_free),
        }
    )


def build_excel(sheets: dict[str, pd.Series | pd.DataFrame]) -> bytes:
    """Write several tables into one Excel file, one sheet each.

    Formula: none.

    Parameters:
        sheets: Maps each sheet name to its table.

    Returns:
        The contents of the .xlsx file.

    Example:
        build_excel({"Metrics": metrics}) is a workbook with one sheet.
    """
    # BytesIO is a file held in memory, so nothing is saved on the server.
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl", datetime_format="yyyy-mm-dd") as writer:
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=name)
    return buffer.getvalue()


def show_summary(metrics: pd.Series, scores: pd.Series, confidence: float) -> None:
    """Show the Risk Score, its four parts and the four metric tiles.

    Formula: none.

    Parameters:
        metrics: The output of calculate_metrics.
        scores: The output of score.sub_scores.
        confidence: Confidence level of the VaR, used in its label.

    Example:
        A Risk Score of 26.7 is shown on the gauge as "Moderate risk".
    """
    level = risk_level(metrics["Risk Score"])
    left, right = st.columns(2)
    with left:
        st.subheader("Risk Score")
        st.plotly_chart(charts.score_gauge(metrics["Risk Score"], level), key="gauge")
        st.markdown(f"**{level}.** 0 is safest, 100 is riskiest.")
    with right:
        st.subheader("What drives the score")
        st.plotly_chart(charts.sub_score_bars(scores), key="sub_scores")
        st.caption("Sharpe counts for 10% of the score, the others for 30% each. VaR here is at 95%.")

    tiles = st.columns(4)
    tiles[0].metric("Volatility (a year)", f"{metrics['Volatility']:.2%}")
    tiles[1].metric(f"VaR {confidence:.0%} (1 day)", f"{metrics['VaR']:.2%}")
    tiles[2].metric("Maximum drawdown", f"{metrics['Maximum drawdown']:.2%}")
    tiles[3].metric("Sharpe ratio", f"{metrics['Sharpe ratio']:.2f}")


def show_charts(
    assets: pd.DataFrame, portfolio: pd.Series, benchmark: pd.Series, var: float, confidence: float
) -> None:
    """Show the five charts below the summary.

    Formula: none.

    Parameters:
        assets: Daily returns of each holding.
        portfolio: Daily portfolio returns.
        benchmark: Daily benchmark returns. Its name is the ticker.
        var: The VaR to mark on the histogram.
        confidence: The confidence level of that VaR.

    Example:
        The first chart compares the portfolio with the benchmark.
    """
    # The label is fixed, so a holding that is also the benchmark cannot clash with it.
    both = pd.DataFrame({"Portfolio": portfolio, f"{benchmark.name} (benchmark)": benchmark})

    left, right = st.columns(2)
    with left:
        st.subheader("Cumulative return")
        st.plotly_chart(charts.cumulative_chart(cumulative_returns(both)), key="cumulative")
        st.subheader("Daily returns")
        st.plotly_chart(charts.return_histogram(portfolio, var, confidence), key="histogram")
    with right:
        st.subheader("Drawdown from the previous high")
        st.plotly_chart(charts.drawdown_chart(drawdown(portfolio)), key="drawdown")
        st.subheader("Rolling 21-day volatility")
        st.plotly_chart(
            charts.rolling_volatility_chart(rolling_volatility(portfolio, window=21)),
            key="rolling",
        )

    st.subheader("Correlation between holdings")
    st.plotly_chart(charts.correlation_heatmap(correlation_matrix(assets)), key="correlation")


def main() -> None:
    """Build the page from top to bottom.

    Formula: none.

    Example:
        streamlit run app/streamlit_app.py
    """
    st.set_page_config(page_title="portrisk", layout="wide")
    st.title("Portfolio risk")

    choices = read_sidebar()
    try:
        assets, portfolio, benchmark = load_returns(choices)
    except ValueError as error:
        # A typo is the user's to fix, so explain it instead of crashing.
        st.error(str(error))
        st.stop()

    first_day, last_day = portfolio.index[0], portfolio.index[-1]
    st.caption(f"{len(portfolio)} daily returns, {first_day:%d %b %Y} to {last_day:%d %b %Y}")
    risk_free, confidence = choices["risk_free"], choices["confidence"]
    metrics = calculate_metrics(portfolio, risk_free, confidence)
    scores = sub_scores(portfolio, risk_free)

    show_summary(metrics, scores, confidence)
    show_charts(assets, portfolio, benchmark, metrics["VaR"], confidence)

    st.subheader(f"Portfolio against {benchmark.name}")
    comparison = benchmark_comparison(portfolio, benchmark, risk_free)
    st.dataframe(comparison.style.format("{:.4f}"))

    labelled = metrics.rename(
        {"VaR": f"VaR {confidence:.0%} (1 day)", "CVaR": f"CVaR {confidence:.0%} (1 day)"}
    )
    sheets = {
        "Metrics": labelled.rename("Value"),
        "Sub-scores": scores.rename("Score out of 100"),
        "Benchmark": comparison,
        "Daily returns": assets.assign(Portfolio=portfolio),
    }
    st.download_button("Download metrics as Excel", build_excel(sheets), "portrisk_metrics.xlsx")


# Streamlit runs this file as the main program. The tests import it instead, and
# then the page must not be drawn.
if __name__ == "__main__":
    main()
