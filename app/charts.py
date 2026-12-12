"""Plotly charts for the dashboard. Each function draws numbers calculated by portrisk."""

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

ACCENT = "#0f6a9c"
ACCENT_PALE = "#8fb9d2"
GREY = "#8a8f98"
RED = "#c8452f"
NEUTRAL = "#f0f2f4"
TRACK = "#e6eaee"
INK = "#12181d"
MUTED = "#56616b"

TEXT_FONT = "Geist, sans-serif"
NUMBER_FONT = "Archivo, sans-serif"

# The level is always written in words next to the colour, so nobody has to rely
# on telling the colours apart.
LEVEL_COLOURS = {
    "Low risk": "#2f8f5b",
    "Moderate risk": "#e8ab00",
    "High risk": "#dd5f1f",
    "Very high risk": "#b3152b",
}

# Where one level ends and the next begins, in the order of LEVEL_COLOURS. They match
# score.risk_level.
LEVEL_LIMITS = [0, 20, 40, 60, 100]

# Risk Scores from docs/calibration.md, so a score can be read against something familiar.
REFERENCE_SCORES = {"60/40": 19.8, "S&P 500": 28.6, "NVIDIA": 73.7, "Bitcoin": 81.5}

# Height in pixels, for charts that do not set their own.
CHART_HEIGHT = 320

# The dial is half a circle, so 100 points cover 180 degrees.
DEGREES_PER_POINT = 1.8

# One look for every chart. "portrisk" is added on top of Plotly's plain white
# template, and the pair becomes the default for each figure made in this file.
pio.templates["portrisk"] = go.layout.Template(
    layout={
        "margin": {"l": 8, "r": 8, "t": 32, "b": 8},
        "font": {"family": TEXT_FONT, "size": 13, "color": MUTED},
        "paper_bgcolor": "rgba(0, 0, 0, 0)",
        "plot_bgcolor": "rgba(0, 0, 0, 0)",
        "legend": {"orientation": "h", "x": 0, "y": 1.14, "font": {"color": INK}},
        "hoverlabel": {
            "bgcolor": "white",
            "bordercolor": "#c9d1d8",
            "font": {"family": TEXT_FONT, "size": 13, "color": INK},
        },
        "xaxis": {
            "showgrid": False,
            "linecolor": "#c9d1d8",
            # Invisible ticks, which only push the dates away from the bottom line.
            "ticks": "outside",
            "ticklen": 6,
            "tickcolor": "rgba(0, 0, 0, 0)",
            "title": {"font": {"size": 13}},
            "automargin": True,
        },
        "yaxis": {
            "gridcolor": TRACK,
            "zeroline": False,
            "nticks": 6,
            "title": {"font": {"size": 13}},
            "automargin": True,
        },
    }
)
pio.templates.default = "plotly_white+portrisk"


def _dial_band(start: float, end: float, colour: str, hover: str) -> go.Barpolar:
    """Draw one curved piece of the Risk Score dial.

    Formula: angle = score * 1.8, because 100 points cover half a circle.

    Parameters:
        start: The score where the piece begins.
        end: The score where it ends.
        colour: Its colour.
        hover: The text shown when the mouse is over it.

    Returns:
        The piece, ready to be added to a chart.

    Example:
        _dial_band(0, 50, "red", "Half") is the left half of the dial, in red.
    """
    return go.Barpolar(
        # Plotly places a bar by its middle, not by its start.
        theta=[(start + end) / 2 * DEGREES_PER_POINT],
        width=[(end - start) * DEGREES_PER_POINT],
        base=0.8,
        r=[0.2],
        marker={"color": colour, "line": {"color": "white", "width": 2}},
        hovertemplate=f"{hover}<extra></extra>",
    )


def _dial_labels(
    labels: dict[str, float], radius: float, position: str = "middle center"
) -> go.Scatterpolar:
    """Write words or numbers around the dial.

    Formula: angle = score * 1.8

    Parameters:
        labels: Maps each text to the score it marks.
        radius: Distance from the centre. The coloured band covers 0.8 to 1.
        position: Where the text goes around its point, in Plotly's words.

    Returns:
        The labels, ready to be added to a chart.

    Example:
        _dial_labels({"50": 50}, 0.7) writes 50 at the top, inside the band.
    """
    return go.Scatterpolar(
        theta=[score * DEGREES_PER_POINT for score in labels.values()],
        r=[radius] * len(labels),
        text=list(labels),
        mode="text",
        textposition=position,
        textfont={"size": 13, "color": MUTED},
        # Without this, labels near the edge of the half circle are cut off.
        cliponaxis=False,
        hoverinfo="skip",
    )


def _dial_marks(scores: list[float]) -> go.Scatterpolar:
    """Draw a short line outside the dial at each given score.

    Formula: angle = score * 1.8

    Parameters:
        scores: The scores to mark.

    Returns:
        The lines, ready to be added to a chart.

    Example:
        _dial_marks([50]) is one short line at the top of the dial.
    """
    angles, radii = [], []
    for score in scores:
        # None lifts the pen, so the lines are not joined to each other.
        angles += [score * DEGREES_PER_POINT, score * DEGREES_PER_POINT, None]
        radii += [1.03, 1.1, None]
    return go.Scatterpolar(
        theta=angles, r=radii, mode="lines", line={"color": INK, "width": 2}, hoverinfo="skip"
    )


def _add_score_text(figure: go.Figure, score: float) -> None:
    """Write the Risk Score in large type in the middle of the dial.

    Formula: none.

    Parameters:
        figure: The dial. It is changed directly.
        score: The Risk Score.

    Example:
        26.74 is written as 26.7, above the words "out of 100".
    """
    # Both texts hang from the centre of the dial, so they stay in place on any screen.
    figure.add_scatterpolar(
        r=[0],
        theta=[0],
        text=[f"{score:.1f}"],
        mode="text",
        textposition="top center",
        textfont={"family": NUMBER_FONT, "size": 64, "color": INK, "weight": 600},
        cliponaxis=False,
        hoverinfo="skip",
    )
    figure.add_trace(_dial_labels({"out of 100": 0}, 0, "bottom center"))


def score_gauge(score: float, level: str) -> go.Figure:
    """Draw the Risk Score as a dial from 0 to 100, with known portfolios marked.

    Formula: angle = score * 1.8

    Parameters:
        score: The Risk Score.
        level: The score in words, from score.risk_level. It sets the colour.

    Returns:
        The chart.

    Example:
        score_gauge(26.7, "Moderate risk") fills about a quarter of the dial.
    """
    figure = go.Figure()
    for name, start, end in zip(LEVEL_COLOURS, LEVEL_LIMITS, LEVEL_LIMITS[1:]):
        hover = f"{name}: {start} to {end}"
        figure.add_trace(_dial_band(start, end, TRACK, hover))
        if score > start:
            figure.add_trace(_dial_band(start, min(score, end), LEVEL_COLOURS[level], hover))

    # 0 and 100 go under the two ends of the band.
    figure.add_trace(_dial_labels({"0": 0, "100": 100}, 0.9, "bottom center"))
    figure.add_trace(_dial_marks(list(REFERENCE_SCORES.values())))
    figure.add_trace(_dial_labels(REFERENCE_SCORES, 1.24))
    _add_score_text(figure, score)

    figure.update_polars(
        # The top half only, read from left to right.
        sector=[0, 180],
        angularaxis={"rotation": 180, "direction": "clockwise", "visible": False},
        radialaxis={"range": [0, 1.3], "visible": False},
        # "overlay" puts the coloured band on top of the grey one, not outside it.
        barmode="overlay",
        bgcolor="rgba(0, 0, 0, 0)",
    )
    return figure.update_layout(
        height=290, showlegend=False, margin={"l": 8, "r": 8, "t": 0, "b": 24}
    )


def score_parts_chart(points: pd.Series, most: pd.Series) -> go.Figure:
    """Draw how many points each metric adds to the Risk Score.

    Formula: points = weight * sub-score. The four add up to the Risk Score.

    Parameters:
        points: The points each metric adds.
        most: The most each metric could add, which is its weight times 100.

    Returns:
        The chart.

    Example:
        8.2 points out of a possible 30 fill about a quarter of that metric's bar.
    """
    # Plotly draws the first bar at the bottom, so sorting up puts the biggest on top.
    points = points.sort_values()
    most = most[points.index]
    # Only the biggest part gets the strong colour. It is the one named in the text.
    colours = [ACCENT_PALE] * (len(points) - 1) + [ACCENT]

    figure = go.Figure()
    figure.add_bar(
        x=most,
        y=points.index,
        marker={"color": TRACK},
        text=[f"{part:.1f} of {limit:.0f}" for part, limit in zip(points, most)],
        textposition="outside",
        textfont={"color": INK},
        hoverinfo="skip",
    )
    figure.add_bar(
        x=points,
        y=points.index,
        marker={"color": colours},
        customdata=100 * points / most,
        hovertemplate="%{y}: sub-score %{customdata:.1f} out of 100<extra></extra>",
    )
    figure.update_traces(orientation="h", width=0.42, marker_cornerradius=3)
    # The range goes past the longest bar to leave room for its label.
    figure.update_xaxes(range=[0, most.max() * 1.5], visible=False)
    figure.update_yaxes(tickfont={"color": INK}, ticksuffix="  ", showgrid=False)
    return figure.update_layout(
        height=190, barmode="overlay", showlegend=False, margin={"l": 0, "r": 0, "t": 0, "b": 0}
    )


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
    for name, colour in zip(growth.columns, [ACCENT, GREY]):
        figure.add_scatter(
            x=growth.index,
            y=growth[name] - 1,
            name=name,
            line={"color": colour, "width": 2},
            hovertemplate="%{y:.1%}",
        )
    figure.update_xaxes(hoverformat="%d %b %Y")
    figure.update_yaxes(tickformat=".0%")
    return figure.update_layout(hovermode="x unified")


def drawdown_chart(drawdowns: pd.Series) -> go.Figure:
    """Draw how far the portfolio was below its previous high on each day.

    Formula: none.

    Parameters:
        drawdowns: Daily drawdown, 0 or below, from risk.drawdown.

    Returns:
        The chart, with the deepest fall written next to its lowest point.

    Example:
        A drawdown of -0.20 is drawn at -20%.
    """
    figure = go.Figure(
        go.Scatter(
            x=drawdowns.index,
            y=drawdowns,
            fill="tozeroy",
            fillcolor="rgba(15, 106, 156, 0.12)",
            line={"color": ACCENT, "width": 2},
            hovertemplate="%{x|%d %b %Y}: %{y:.1%}<extra></extra>",
        )
    )
    worst_day = drawdowns.idxmin()
    # Near the right edge there is no room for text after the point, so it goes before it.
    in_first_half = worst_day < drawdowns.index[len(drawdowns) // 2]
    figure.add_annotation(
        x=worst_day,
        y=drawdowns.min(),
        text=f"{drawdowns.min():.1%} on {worst_day:%d %b %Y}",
        showarrow=False,
        xanchor="left" if in_first_half else "right",
        xshift=10 if in_first_half else -10,
        font={"color": INK},
    )
    figure.update_yaxes(tickformat=".0%")
    return figure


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
            marker={"color": ACCENT},
            hovertemplate="%{x}: %{y} days<extra></extra>",
        )
    )
    figure.add_vline(
        x=-var,
        line={"color": INK, "width": 1.5, "dash": "dash"},
        annotation_text=f"{confidence:.0%} VaR: {var:.2%}",
        annotation_position="top left",
        annotation_font_color=INK,
    )
    figure.update_xaxes(tickformat=".1%", title="Daily return")
    figure.update_yaxes(title="Number of days")
    # Taller than the other charts, to match the table beside it.
    # The gap separates the bars. A white outline would hide bars of a single day.
    return figure.update_layout(height=390, bargap=0.08)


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
            line={"color": ACCENT, "width": 2},
            hovertemplate="%{x|%d %b %Y}: %{y:.1%}<extra></extra>",
        )
    )
    # Starting at zero keeps small changes from looking like large ones.
    figure.update_yaxes(tickformat=".0%", rangemode="tozero")
    return figure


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
            colorscale=[[0.0, RED], [0.5, NEUTRAL], [1.0, ACCENT]],
            colorbar={"thickness": 10, "outlinewidth": 0, "tickvals": [-1, 0, 1]},
            texttemplate="%{z:.2f}",
            xgap=2,
            ygap=2,
            hovertemplate="%{y} and %{x}: %{z:.2f}<extra></extra>",
        )
    )
    # Reversed, so the diagonal runs from the top left like in a printed table.
    # The category type stops numeric tickers, such as 7203, becoming an axis scale.
    figure.update_yaxes(autorange="reversed", type="category", nticks=0)
    figure.update_xaxes(type="category")
    return figure.update_layout(height=440, margin={"t": 8})
