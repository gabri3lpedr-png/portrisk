"""Plotly charts for the dashboard. Each function draws numbers calculated by portrisk."""

import pandas as pd
import plotly.graph_objects as go

BLUE = "#257de0"
ORANGE = "#f47230"
RED = "#ec4647"
NEUTRAL = "#efefef"
INK = "#191919"
MUTED = "#666666"

# The gauge colour always appears next to the level in words, so nobody has to
# rely on telling the colours apart.
LEVEL_COLOURS = {
    "Low risk": "#0aac23",
    "Moderate risk": "#fbb315",
    "High risk": "#f18a59",
    "Very high risk": "#dc3c3d",
}


def _style(figure: go.Figure, height: int = 320) -> go.Figure:
    """Give every chart the same size, margins and legend position.

    Formula: none.

    Parameters:
        figure: The chart to style.
        height: Height in pixels.

    Returns:
        The same chart, styled.

    Example:
        _style(go.Figure()) is an empty chart 320 pixels high.
    """
    figure.update_layout(
        height=height,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        legend={"orientation": "h", "y": 1.12, "x": 0},
    )
    return figure


def score_gauge(score: float, level: str) -> go.Figure:
    """Draw the Risk Score as a dial from 0 to 100.

    Formula: none.

    Parameters:
        score: The Risk Score.
        level: The score in words, from score.risk_level. It sets the colour.

    Returns:
        The chart.

    Example:
        score_gauge(26.7, "Moderate risk") fills about a quarter of the dial.
    """
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"valueformat": ".1f", "font": {"size": 56, "color": INK}},
            gauge={
                "axis": {"range": [0, 100], "tickvals": [0, 20, 40, 60, 80, 100]},
                "bar": {"color": LEVEL_COLOURS[level], "thickness": 1.0},
                "bgcolor": NEUTRAL,
                "borderwidth": 0,
            },
        )
    )
    _style(figure, height=260)

    # The 0 and 100 labels sit outside the dial, so they need wider margins.
    return figure.update_layout(margin={"l": 40, "r": 40})


def sub_score_bars(scores: pd.Series) -> go.Figure:
    """Draw the four sub-scores as horizontal bars.

    Formula: none.

    Parameters:
        scores: One sub-score per metric, from score.sub_scores.

    Returns:
        The chart.

    Example:
        A sub-score of 25 is a bar a quarter of the full width.
    """
    # Plotly draws the first bar at the bottom, so the order is reversed.
    ordered = scores.iloc[::-1]
    figure = go.Figure(
        go.Bar(
            x=ordered.values,
            y=ordered.index,
            orientation="h",
            width=0.45,
            marker={"color": BLUE, "cornerradius": 4},
            text=ordered.map("{:.0f}".format),
            textposition="outside",
            hovertemplate="%{y}: %{x:.1f} out of 100<extra></extra>",
        )
    )
    # The range goes past 100 to leave room for the label of a full bar.
    figure.update_xaxes(range=[0, 108], tickvals=[0, 25, 50, 75, 100])
    return _style(figure, height=260)


def cumulative_chart(growth: pd.DataFrame) -> go.Figure:
    """Draw the total return of the portfolio and the benchmark over time.

    Formula: total return = growth of 1 unit - 1

    Parameters:
        growth: Growth of 1 unit, from returns.cumulative_returns. The first
            column is the portfolio and the second is the benchmark.

    Returns:
        The chart.

    Example:
        Growth of 1.25 is drawn at 25%.
    """
    figure = go.Figure()
    for name, colour in zip(growth.columns, [BLUE, ORANGE]):
        figure.add_scatter(
            x=growth.index,
            y=growth[name] - 1,
            name=name,
            line={"color": colour, "width": 2},
            hovertemplate="%{y:.1%}",
        )
    figure.update_yaxes(tickformat=".0%")
    figure.update_layout(hovermode="x unified")
    return _style(figure)


def drawdown_chart(drawdowns: pd.Series) -> go.Figure:
    """Draw how far the portfolio was below its previous high on each day.

    Formula: none.

    Parameters:
        drawdowns: Daily drawdown, 0 or below, from risk.drawdown.

    Returns:
        The chart.

    Example:
        A drawdown of -0.20 is drawn at -20%.
    """
    figure = go.Figure(
        go.Scatter(
            x=drawdowns.index,
            y=drawdowns,
            fill="tozeroy",
            fillcolor="rgba(37, 125, 224, 0.10)",
            line={"color": BLUE, "width": 2},
            hovertemplate="%{x|%d %b %Y}: %{y:.1%}<extra></extra>",
        )
    )
    figure.update_yaxes(tickformat=".0%")
    return _style(figure)


def return_histogram(returns: pd.Series, var: float, confidence: float) -> go.Figure:
    """Draw how often each size of daily return happened, with the VaR marked.

    Formula: none. The line sits at -var, because VaR is a positive loss.

    Parameters:
        returns: Daily portfolio returns.
        var: The VaR to mark, from risk.historical_var.
        confidence: The confidence level of that VaR, used in the label.

    Returns:
        The chart.

    Example:
        A VaR of 0.015 at 0.95 draws a line at -1.5%, labelled "95% VaR: 1.50%".
    """
    figure = go.Figure(
        go.Histogram(
            x=returns,
            nbinsx=60,
            marker={"color": BLUE, "line": {"color": "white", "width": 1}},
            hovertemplate="%{x}: %{y} days<extra></extra>",
        )
    )
    figure.add_vline(
        x=-var,
        line={"color": MUTED, "width": 1.5, "dash": "dash"},
        annotation_text=f"{confidence:.0%} VaR: {var:.2%}",
        annotation_position="top left",
    )
    figure.update_xaxes(tickformat=".1%", title="Daily return")
    figure.update_yaxes(title="Number of days")
    return _style(figure)


def rolling_volatility_chart(rolling: pd.Series) -> go.Figure:
    """Draw how the portfolio's volatility changed over time.

    Formula: none.

    Parameters:
        rolling: Annualised rolling volatility, from risk.rolling_volatility.

    Returns:
        The chart.

    Example:
        A rolling volatility of 0.15 is drawn at 15%.
    """
    figure = go.Figure(
        go.Scatter(
            x=rolling.index,
            y=rolling,
            line={"color": BLUE, "width": 2},
            hovertemplate="%{x|%d %b %Y}: %{y:.1%}<extra></extra>",
        )
    )
    # Starting at zero keeps small changes from looking like large ones.
    figure.update_yaxes(tickformat=".0%", rangemode="tozero")
    return _style(figure)


def correlation_heatmap(correlations: pd.DataFrame) -> go.Figure:
    """Draw the correlation of every pair of assets as a coloured grid.

    Formula: none.

    Parameters:
        correlations: The matrix from matrices.correlation_matrix.

    Returns:
        The chart.

    Example:
        A correlation of -1 is red, 0 is grey and 1 is blue.
    """
    figure = go.Figure(
        go.Heatmap(
            z=correlations.values,
            x=correlations.columns,
            y=correlations.index,
            # A fixed range keeps a colour meaning the same for every portfolio.
            zmin=-1,
            zmax=1,
            colorscale=[[0.0, RED], [0.5, NEUTRAL], [1.0, BLUE]],
            texttemplate="%{z:.2f}",
            xgap=2,
            ygap=2,
            hovertemplate="%{y} and %{x}: %{z:.2f}<extra></extra>",
        )
    )
    # Reversed, so the diagonal runs from the top left like in a printed table.
    # The category type stops numeric tickers, such as 7203, becoming an axis scale.
    figure.update_yaxes(autorange="reversed", type="category")
    figure.update_xaxes(type="category")
    return _style(figure, height=420)
