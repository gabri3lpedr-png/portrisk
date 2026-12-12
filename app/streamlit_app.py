"""portrisk dashboard. Run from the project folder: streamlit run app/streamlit_app.py

This file reads the user's choices and shows results. Every metric is
calculated by the portrisk library, not here.
"""

import re
from io import BytesIO
from pathlib import Path

import charts
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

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
from portrisk.score import SCORE_SETTINGS, risk_level, risk_score, sub_scores
from presets import (
    CUSTOM,
    CUSTOM_DESCRIPTION,
    DEFAULT_PRESET,
    PRESETS,
    empty_table,
    preset_table,
)

# With fewer days than this, the worst 5% is only one or two days.
MINIMUM_DAYS = 30

STYLE_FILE = Path(__file__).parent / "style.css"
REPO_URL = "https://github.com/gabri3lpedr-png/portrisk"

# Rows of the benchmark table that are plain numbers. All the others are percentages.
RATIO_ROWS = ["Sharpe ratio", "Sortino ratio", "Beta", "Correlation"]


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


def load_preset(name: str) -> None:
    """Fill the holdings table with a preset, or empty it, and forget any edits.

    Formula: none.

    Parameters:
        name: A name from presets.PRESETS, or "Custom" for an empty table.

    Example:
        load_preset("Energy transition") puts ICLN in the first row.
    """
    st.session_state["table_preset"] = name
    # Streamlit remembers edits under the table's key. A new key is a new table,
    # so the edits are forgotten.
    st.session_state["table_version"] = st.session_state.get("table_version", 0) + 1


def choose_preset() -> None:
    """React to a click on the preset selector.

    Formula: none.

    Example:
        Choosing "Custom" empties the table, ready for a new portfolio.
    """
    load_preset(st.session_state["preset"])


def mark_as_custom() -> None:
    """Switch the preset selector to "Custom" and keep the edited table.

    Formula: none.

    Example:
        Changing a weight calls this, because the table is no longer the preset.
    """
    # Streamlit calls choose_preset only when the user clicks the selector, not when
    # the code changes it. So this does not empty the table.
    st.session_state["preset"] = CUSTOM


def reset_portfolio() -> None:
    """Go back to the default preset.

    Formula: none.

    Example:
        Clicking "Reset to default" calls this before the page is redrawn.
    """
    st.session_state["preset"] = DEFAULT_PRESET
    load_preset(DEFAULT_PRESET)


def read_holdings() -> tuple[str, pd.DataFrame]:
    """Show the preset selector and the editable table of tickers and weights.

    Formula: none.

    Returns:
        The name of the active preset, and the table as the user left it. The table
        is not checked yet.

    Example:
        Without any changes, the first row is AAPL with a weight of 0.20.
    """
    st.header("Holdings", anchor=False)
    # The functions given to on_change and on_click run before the page is redrawn,
    # so the selector and the table always agree.
    preset = st.radio("Preset", [*PRESETS, CUSTOM], key="preset", on_change=choose_preset)
    st.caption("Use Yahoo Finance tickers. A weight of 0.20 means 20%.")
    start = st.session_state.get("table_preset", DEFAULT_PRESET)
    table = st.data_editor(
        empty_table() if start == CUSTOM else preset_table(start),
        key=f"holdings_{st.session_state.get('table_version', 0)}",
        on_change=mark_as_custom,
        num_rows="dynamic",
        hide_index=True,
        # Empty cells would otherwise show the word "None".
        placeholder="",
        column_config={
            "Ticker": st.column_config.TextColumn(help="Yahoo Finance symbol, e.g. AAPL"),
            "Weight": st.column_config.NumberColumn(format="%.2f", help="0.20 means 20%"),
        },
    )
    st.caption(f"Weights add up to {table['Weight'].sum():.2f}. They must add up to 1.")
    if preset == CUSTOM:
        st.caption("Enter any Yahoo Finance tickers and weights that add up to 100%.")
    st.button("Reset to default", on_click=reset_portfolio, width="stretch")
    return preset, table


def read_sidebar() -> dict:
    """Show the input controls and collect what the user chose.

    Formula: none.

    Returns:
        The raw choices. They are not checked yet.

    Example:
        Without any changes, read_sidebar()["benchmark"] is "SPY".
    """
    with st.sidebar:
        preset, table = read_holdings()

        st.header("Comparison", anchor=False)
        st.caption("What to measure against, and how far back to look.")
        benchmark = st.text_input("Benchmark", "SPY", help="SPY tracks the S&P 500")
        years = st.selectbox("Lookback (years)", [1, 3, 5], index=1)

        st.header("Assumptions", anchor=False)
        st.caption("The risk-free rate is what cash earns. The Sharpe ratio uses it.")
        risk_free = st.number_input("Risk-free rate (% a year)", 0.0, 20.0, 4.0, 0.25)
        confidence = st.selectbox("VaR confidence (%)", [90, 95, 99], index=1)

    return {
        "preset": preset,
        "table": table,
        "benchmark": benchmark,
        "years": years,
        "risk_free": risk_free / 100,
        "confidence": confidence / 100,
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


def format_comparison(comparison: pd.DataFrame, benchmark_name: str) -> pd.DataFrame:
    """Turn the benchmark table into text that is easy to read.

    Formula: none. Ratios get two decimals, the rest become percentages.

    Parameters:
        comparison: The output of performance.benchmark_comparison.
        benchmark_name: The benchmark's ticker, used as the column title.

    Returns:
        The same table, as text.

    Example:
        A volatility of 0.1643 becomes "16.43%", and a beta of 0.9 becomes "0.90".
    """
    rows = {}
    for name, row in comparison.iterrows():
        style = "{:.2f}" if name in RATIO_ROWS else "{:.2%}"
        rows[name] = row.map(style.format)
    # Built this way, pandas makes one column per measure; .T flips it to one row per measure.
    return pd.DataFrame(rows).T.rename(columns={"Benchmark": benchmark_name})


def describe_driver(points: pd.Series) -> str:
    """Say in one sentence which metric adds the most to the Risk Score.

    Formula: none. The biggest driver is the metric with the most points.

    Parameters:
        points: The points each metric adds. They add up to the Risk Score.

    Returns:
        The sentence.

    Example:
        "Volatility is the biggest driver, adding 8.2 of the 26.7 points."
    """
    if points.max() == 0:
        return "None of the four metrics adds any risk."
    return (
        f"{points.idxmax()} is the biggest driver, "
        f"adding {points.max():.1f} of the {points.sum():.1f} points."
    )


def card(name: str, height: str = "stretch") -> DeltaGenerator:
    """Make a white card to put content in.

    Formula: none.

    Parameters:
        name: A unique name. style.css styles every key that starts with "card_".
        height: "stretch" makes cards that share a row end level. "content" keeps a
            short card short.

    Returns:
        The card, to be used in a "with" statement.

    Example:
        with card("notes"): st.write("Hello")
    """
    return st.container(border=True, key=f"card_{name}", height=height)


def show_chart(figure: go.Figure, key: str, description: str) -> None:
    """Show one chart in the dashboard's own style.

    Formula: none.

    Parameters:
        figure: A chart from charts.py.
        key: A unique name for the chart.
        description: What the chart shows, for people who use a screen reader.

    Example:
        show_chart(figure, "drawdown", "Line chart of the drawdown")
    """
    # theme=None stops Streamlit from replacing the template made in charts.py.
    st.plotly_chart(
        figure,
        key=key,
        theme=None,
        height=int(figure.layout.height or charts.CHART_HEIGHT),
        alt=description,
        config={"displayModeBar": False},
    )


def show_chart_card(title: str, note: str, figure: go.Figure, key: str) -> None:
    """Show a card with a title, a short explanation and a chart.

    Formula: none.

    Parameters:
        title: The heading.
        note: One sentence on what the chart shows.
        figure: A chart from charts.py.
        key: A unique name for the chart.

    Example:
        show_chart_card("Drawdown", "Distance below the last high.", figure, "drawdown")
    """
    with card(key):
        st.header(title, anchor=False)
        st.caption(note)
        show_chart(figure, key, f"{title}. {note}")


def show_score_parts(level: str, scores: pd.Series) -> None:
    """Show the risk level, the biggest driver and the points behind the score.

    Formula: points = weight * sub-score, so the points add up to the score.

    Parameters:
        level: The score in words, from score.risk_level.
        scores: The output of score.sub_scores.

    Example:
        A volatility sub-score of 27.4 with a weight of 30% adds 8.2 points.
    """
    weights = pd.Series({name: setting["weight"] for name, setting in SCORE_SETTINGS.items()})
    points = scores * weights
    # "Very high risk" becomes the class name "level-very-high" in style.css.
    level_class = level.removesuffix(" risk").lower().replace(" ", "-")

    st.markdown(
        f'<span class="level level-{level_class}">{level}</span>'
        f'<p class="driver">{describe_driver(points)}</p>',
        unsafe_allow_html=True,
    )
    show_chart(
        charts.score_parts_chart(points, 100 * weights),
        "sub_scores",
        "Points each metric adds to the Risk Score",
    )
    st.caption("Grey shows the most each metric can add. The VaR here is always at 95%.")


def show_score(score: float, scores: pd.Series) -> None:
    """Show the Risk Score on its dial, next to what it is made of.

    Formula: none.

    Parameters:
        score: The Risk Score.
        scores: The output of score.sub_scores.

    Example:
        A Risk Score of 26.7 is shown on the dial and labelled "Moderate risk".
    """
    level = risk_level(score)
    with card("score"):
        dial, parts = st.columns([6, 5], gap="large")
        with dial:
            st.header("Risk Score", anchor=False)
            show_chart(
                charts.score_gauge(score, level), "gauge", f"Risk Score {score:.1f}, {level}"
            )
            st.caption("Outer marks: reference portfolios over the 3 years to 11 Dec 2026.")
        with parts:
            show_score_parts(level, scores)


def describe_tiles(metrics: pd.Series, confidence: float) -> list[tuple[str, str, str]]:
    """Prepare the label, value and plain-English hint of each metric tile.

    Formula: losses pass a 95% VaR on 1 day in 1 / (1 - 0.95) = 20.

    Parameters:
        metrics: The output of calculate_metrics.
        confidence: Confidence level of the VaR, used in its label and hint.

    Returns:
        One (label, value, hint) per tile.

    Example:
        At 99% confidence the VaR hint says "1 day in 100".
    """
    # round() because computers store 0.95 inexactly, which gives 19.999... here.
    days = round(1 / (1 - confidence))
    return [
        (
            "Volatility (a year)",
            f"{metrics['Volatility']:.2%}",
            "The usual size of a year's swings, up or down",
        ),
        (
            f"VaR {confidence:.0%} (1 day)",
            f"{metrics['VaR']:.2%}",
            f"Losses were bigger than this on 1 day in {days}",
        ),
        (
            "Maximum drawdown",
            f"{metrics['Maximum drawdown']:.2%}",
            "The deepest fall from a previous high",
        ),
        (
            "Sharpe ratio",
            f"{metrics['Sharpe ratio']:.2f}",
            "Return above cash for each unit of risk",
        ),
    ]


def show_tiles(metrics: pd.Series, confidence: float) -> None:
    """Show the four headline metrics side by side.

    Formula: none.

    Parameters:
        metrics: The output of calculate_metrics.
        confidence: Confidence level of the VaR.

    Example:
        The first tile is the volatility, e.g. 16.43%.
    """
    with st.container(key="tiles"):
        columns = st.columns(4)
        for number, (label, value, hint) in enumerate(describe_tiles(metrics, confidence)):
            with columns[number], card(f"tile_{number}"):
                st.metric(label, value)
                st.caption(hint)


def show_returns_tab(
    portfolio: pd.Series, var: float, confidence: float, comparison: pd.DataFrame, name: str
) -> None:
    """Show the spread of daily returns and the benchmark table.

    Formula: none.

    Parameters:
        portfolio: Daily portfolio returns.
        var: The VaR to mark on the histogram.
        confidence: The confidence level of that VaR.
        comparison: The output of performance.benchmark_comparison.
        name: The benchmark's ticker.

    Example:
        With SPY as the benchmark, the table's second column is titled "SPY".
    """
    left, right = st.columns([3, 2])
    with left:
        show_chart_card(
            "Daily returns",
            "How many days ended with each gain or loss.",
            charts.return_histogram(portfolio, var, confidence),
            "histogram",
        )
    with right, card("benchmark"):
        st.header(f"Portfolio against {name}", anchor=False)
        st.caption("The same days and the same risk-free rate for both.")
        st.table(format_comparison(comparison, name))


def show_risk_tab(portfolio: pd.Series) -> None:
    """Show the drawdown and the rolling volatility.

    Formula: none.

    Parameters:
        portfolio: Daily portfolio returns.

    Example:
        The charts share their dates, so a fall can be matched with a jump in volatility.
    """
    show_chart_card(
        "Drawdown",
        "How far the portfolio was below its previous high.",
        charts.drawdown_chart(drawdown(portfolio)),
        "drawdown",
    )
    show_chart_card(
        "Rolling 21-day volatility",
        "Volatility over the last month of trading, as a yearly figure.",
        charts.rolling_volatility_chart(rolling_volatility(portfolio, window=21)),
        "rolling",
    )


def show_correlation_tab(assets: pd.DataFrame) -> None:
    """Show the correlation grid and how to read it.

    Formula: none.

    Parameters:
        assets: Daily returns of each holding.

    Example:
        Two holdings that always move together show 1.00.
    """
    left, right = st.columns([3, 1])
    with left:
        show_chart_card(
            "Correlation between holdings",
            "How closely each pair of holdings moves together.",
            charts.correlation_heatmap(correlation_matrix(assets)),
            "correlation",
        )
    with right, card("reading", height="content"):
        st.header("How to read it", anchor=False)
        st.caption("Each number is between -1 and 1.")
        st.markdown("**Near 1:** the two rise and fall together, so they spread little risk.")
        st.markdown("**Near 0:** their moves are mostly unrelated.")
        st.markdown("**Below 0:** one tends to rise when the other falls.")
        st.markdown("Low numbers are why a mix of holdings can be calmer than its parts.")


def show_brand() -> None:
    """Show the project's name and what it does.

    Formula: none.

    Example:
        This is drawn before the prices load, so the page is never blank.
    """
    st.markdown(
        '<div class="brand"><div><h1>portrisk</h1>'
        "<p>Your portfolio's risk in one number</p></div></div>",
        unsafe_allow_html=True,
    )


def show_period(returns: pd.Series) -> None:
    """Show the dates the results cover.

    Formula: none.

    Parameters:
        returns: Daily portfolio returns.

    Example:
        "13 Dec 2023 to 11 Dec 2026", with "752 daily returns" below it.
    """
    first_day, last_day = returns.index[0], returns.index[-1]
    st.markdown(
        f'<div class="period"><strong>{first_day:%d %b %Y} to {last_day:%d %b %Y}</strong>'
        f"<span>{len(returns)} daily returns</span></div>",
        unsafe_allow_html=True,
    )


def show_preset(name: str) -> None:
    """Show which preset is active, as a coloured badge with its description.

    Formula: none.

    Parameters:
        name: A name from presets.PRESETS, or "Custom".

    Example:
        The badge of "Energy transition" is green. The default preset's is blue.
    """
    if name == CUSTOM:
        label, badge, description = "Custom portfolio", "custom", CUSTOM_DESCRIPTION
    else:
        preset = PRESETS[name]
        label, badge, description = f"Portfolio: {name}", preset["badge"], preset["description"]
    st.markdown(
        f'<div class="preset"><span class="preset-badge preset-{badge}">{label}</span>'
        f"<span>{description}</span></div>",
        unsafe_allow_html=True,
    )


def describe_next_step(table: pd.DataFrame, error: str) -> str:
    """Say what is still missing from a custom portfolio.

    Formula: none.

    Parameters:
        table: The edited table, with columns "Ticker" and "Weight".
        error: Why the portfolio cannot be used yet. It is the answer when the table
            itself is complete, e.g. when a ticker does not exist.

    Returns:
        One or two sentences.

    Example:
        Weights of 0.5 and 0.4 give "Your weights add up to 90.0% so far. ..."
    """
    filled = table.dropna(how="all")
    total = filled["Weight"].sum()
    if filled.empty:
        return "Start by typing a ticker, such as AAPL, in the first row."
    if filled.isna().any(axis=None):
        return "Every row needs both a ticker and a weight."
    # The same tolerance as validate_weights, because decimals are stored inexactly.
    if abs(total - 1) > 1e-6:
        return f"Your weights add up to {total:.1%} so far. They need to add up to 100%."
    return error


def show_custom_prompt(table: pd.DataFrame, error: str) -> None:
    """Invite the user to fill in the table, in place of the results.

    Formula: none.

    Parameters:
        table: The edited table.
        error: Why the portfolio cannot be used yet.

    Example:
        This is what "Custom" shows until the tickers and weights are valid.
    """
    with card("prompt"):
        st.header("Build your own portfolio", anchor=False)
        st.markdown(
            "Fill in the Holdings table in the sidebar with Yahoo Finance tickers and weights. "
            "A weight of 0.40 means 40%. Your Risk Score and charts will appear here."
        )
        st.markdown(f"**Next step:** {describe_next_step(table, error)}")


def show_footer(excel_file: bytes) -> None:
    """Show the method in short, the links and the Excel download.

    Formula: none.

    Parameters:
        excel_file: The output of build_excel.

    Example:
        The links open the GitHub repository and docs/methodology.md.
    """
    with st.container(key="footer"):
        note, download = st.columns([3, 1], gap="large")
        note.caption(
            "Daily closing prices from Yahoo Finance, adjusted for dividends and splits. "
            "Past risk does not predict future risk, and this is not investment advice. "
            f"Read the [methodology]({REPO_URL}/blob/main/docs/methodology.md) "
            f"or the [source code]({REPO_URL}) on GitHub."
        )
        download.download_button(
            "Download Excel", excel_file, "portrisk_metrics.xlsx", width="stretch"
        )


def show_overview_tab(
    metrics: pd.Series,
    scores: pd.Series,
    confidence: float,
    portfolio: pd.Series,
    benchmark: pd.Series,
) -> None:
    """Show the Risk Score, the four tiles and the return over time.

    Formula: none.

    Parameters:
        metrics: The output of calculate_metrics.
        scores: The output of score.sub_scores.
        confidence: Confidence level of the VaR.
        portfolio: Daily portfolio returns.
        benchmark: Daily benchmark returns. Its name is the ticker.

    Example:
        The chart at the bottom compares the portfolio with the benchmark.
    """
    show_score(metrics["Risk Score"], scores)
    show_tiles(metrics, confidence)
    # The label is fixed, so a holding that is also the benchmark cannot clash with it.
    both = pd.DataFrame({"Portfolio": portfolio, f"{benchmark.name} (benchmark)": benchmark})
    show_chart_card(
        "Cumulative return",
        f"Total gain or loss since the first day, next to {benchmark.name}.",
        charts.cumulative_chart(cumulative_returns(both)),
        "cumulative",
    )


def show_results(
    assets: pd.DataFrame, portfolio: pd.Series, benchmark: pd.Series, choices: dict
) -> None:
    """Calculate everything and show it in four tabs, then the footer.

    Formula: none.

    Parameters:
        assets: Daily returns of each holding.
        portfolio: Daily portfolio returns.
        benchmark: Daily benchmark returns. Its name is the ticker.
        choices: The output of read_sidebar.

    Example:
        The Overview tab opens first, with the Risk Score at the top.
    """
    risk_free, confidence = choices["risk_free"], choices["confidence"]
    metrics = calculate_metrics(portfolio, risk_free, confidence)
    scores = sub_scores(portfolio, risk_free)
    comparison = benchmark_comparison(portfolio, benchmark, risk_free)

    overview, returns_tab, risk_tab, correlation_tab = st.tabs(
        ["Overview", "Returns", "Risk", "Correlation"]
    )
    with overview:
        show_overview_tab(metrics, scores, confidence, portfolio, benchmark)
    with returns_tab:
        show_returns_tab(portfolio, metrics["VaR"], confidence, comparison, benchmark.name)
    with risk_tab:
        show_risk_tab(portfolio)
    with correlation_tab:
        show_correlation_tab(assets)

    labelled = metrics.rename(
        {"VaR": f"VaR {confidence:.0%} (1 day)", "CVaR": f"CVaR {confidence:.0%} (1 day)"}
    )
    sheets = {
        "Metrics": labelled.rename("Value"),
        "Sub-scores": scores.rename("Score out of 100"),
        "Benchmark": comparison,
        "Daily returns": assets.assign(Portfolio=portfolio),
    }
    show_footer(build_excel(sheets))


def main() -> None:
    """Build the page from top to bottom.

    Formula: none.

    Example:
        streamlit run app/streamlit_app.py
    """
    st.set_page_config(page_title="portrisk", layout="wide")
    st.markdown(
        f"<style>{STYLE_FILE.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True
    )
    brand, period = st.columns([3, 2], vertical_alignment="center")
    with brand:
        show_brand()

    choices = read_sidebar()
    show_preset(choices["preset"])
    try:
        assets, portfolio, benchmark = load_returns(choices)
    except ValueError as error:
        # An unfinished custom portfolio is not a mistake, so it gets a prompt. Any other
        # error is a typo for the user to fix, so explain it instead of crashing.
        if choices["preset"] == CUSTOM:
            show_custom_prompt(choices["table"], str(error))
        else:
            st.error(str(error))
        st.stop()

    with period:
        show_period(portfolio)
    show_results(assets, portfolio, benchmark, choices)


# Streamlit runs this file as the main program. The tests import it instead, and
# then the page must not be drawn.
if __name__ == "__main__":
    main()
