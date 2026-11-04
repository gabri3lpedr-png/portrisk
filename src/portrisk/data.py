"""Download daily prices, cache them locally, and check portfolio weights."""

from pathlib import Path

import pandas as pd
import yfinance as yf


def _cache_path(tickers: list[str], start: str, end: str, cache_dir: str | Path) -> Path:
    """Work out which CSV file holds the prices for this request.

    Formula: <cache_dir>/<sorted tickers joined by _>_<start>_<end>.csv

    Parameters:
        tickers: Ticker symbols, e.g. ["MSFT", "AAPL"].
        start: First date, as "YYYY-MM-DD".
        end: End date, as "YYYY-MM-DD".
        cache_dir: Folder that holds the cached CSV files.

    Returns:
        The path of the CSV file. The file itself may not exist yet.

    Example:
        >>> _cache_path(["MSFT", "AAPL"], "2024-01-01", "2024-02-01", "cache").name
        'AAPL_MSFT_2024-01-01_2024-02-01.csv'
    """
    # Sorting means the same tickers in a different order reuse the same file
    # instead of downloading everything a second time.
    ticker_part = "_".join(sorted(tickers))
    return Path(cache_dir) / f"{ticker_part}_{start}_{end}.csv"


def _download_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download daily adjusted closing prices from Yahoo Finance.

    Formula: none. auto_adjust=True makes Yahoo rewrite past prices so that
    dividends and stock splits do not appear as false gains or losses.

    Parameters:
        tickers: Ticker symbols, e.g. ["AAPL", "MSFT"].
        start: First date to include, as "YYYY-MM-DD".
        end: Day after the last date to include. yfinance excludes this date.

    Returns:
        A DataFrame with one column per ticker and one row per trading day.

    Raises:
        ValueError: If no data came back, or if any ticker has no prices.

    Example:
        >>> _download_prices(["AAPL"], "2024-01-02", "2024-01-04")  # doctest: +SKIP
        Two rows of AAPL prices, for 2 and 3 January 2024.
    """
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)

    # yfinance only prints a warning when a download fails. We raise a real
    # error, otherwise a typo or lost connection would be saved into the cache.
    if raw.empty:
        raise ValueError(f"No data downloaded for {tickers}. Check the tickers and your connection.")

    prices = raw["Close"].dropna(how="all")
    missing = [t for t in tickers if t not in prices.columns or prices[t].isna().all()]
    if missing:
        raise ValueError(f"No prices downloaded for {missing}. Check the tickers and your connection.")
    return prices


def load_prices(
    tickers: list[str], start: str, end: str, cache_dir: str | Path = "data/cache"
) -> pd.DataFrame:
    """Get daily adjusted closing prices, downloading only if not already cached.

    Formula: none. If the CSV for this request exists, read it. If not, download
    the prices, save them as that CSV, then read it.

    Parameters:
        tickers: Ticker symbols, e.g. ["AAPL", "MSFT"].
        start: First date to include, as "YYYY-MM-DD".
        end: Day after the last date to include. yfinance excludes this date.
        cache_dir: Folder for the CSV files, relative to where Python is running.

    Returns:
        A DataFrame with a date index and one column per ticker, in the order
        requested. Rows where every price is missing are dropped.

    Raises:
        ValueError: If a download returns no prices for any of the tickers.

    Example:
        >>> load_prices(["AAPL"], "2024-01-02", "2024-01-04")  # doctest: +SKIP
        Two rows of AAPL prices, for 2 and 3 January 2024.
    """
    path = _cache_path(tickers, start, end, cache_dir)

    if not path.exists():
        prices = _download_prices(tickers, start, end)
        path.parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(path)

    # Always reading from the file means a fresh download and a cache hit give
    # exactly the same result, so there is only one behaviour to test.
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    return prices[tickers]


def validate_weights(weights: dict[str, float]) -> pd.Series:
    """Check that portfolio weights are valid and return them as a Series.

    Formula: every weight >= 0, and |sum of weights - 1| <= 0.000001

    Parameters:
        weights: Maps each ticker to its share of the portfolio.

    Returns:
        The weights as a pandas Series, labelled by ticker.

    Raises:
        ValueError: If a weight is missing or negative, or the sum is not 1.

    Example:
        >>> validate_weights({"AAPL": 0.6, "MSFT": 0.4}).sum()
        np.float64(1.0)
    """
    # dtype=float means an empty dict fails the sum check below with a clear
    # message, rather than pandas guessing a type for an empty Series.
    series = pd.Series(weights, dtype=float)

    # This must come first: .sum() skips missing values, so {"A": 1.0, "B": NaN}
    # would otherwise pass the sum check.
    if series.isna().any():
        raise ValueError(f"Weights must not be missing: {weights}")
    if (series < 0).any():
        raise ValueError(f"Weights must not be negative: {weights}")

    total = series.sum()
    # Computers store decimals approximately, so 0.1 + 0.2 is not exactly 0.3.
    # Testing for exactly 1 would reject valid portfolios, hence the tolerance.
    if abs(total - 1) > 1e-6:
        raise ValueError(f"Weights must sum to 1, but they sum to {total}")
    return series
