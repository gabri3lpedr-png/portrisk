# portrisk progress

## Stage 1: setup, data, returns, volatility (complete, 3 Nov 2026)

### What was built
- Project structure, `.venv`, `requirements.txt`, `pyproject.toml`, `.gitignore`, git repository.
- `data.py`: `load_prices` (download, CSV cache), `validate_weights`.
- `returns.py`: `simple_returns`, `log_returns`, `portfolio_returns`, `cumulative_returns`.
- `risk.py`: `volatility`, `rolling_volatility`.
- `notebooks/demo.ipynb`: quick check on the example portfolio with live data.
- `docs/learning/stage1.md`: beginner learning note.
- Empty placeholders for later stages: `performance.py`, `matrices.py`, `score.py`, `app/streamlit_app.py`.

### Test status
- 29 of 29 tests pass, with no network access (Python 3.14.8, pandas 3.1.0, yfinance 1.7.0).
- Live check for 3 Nov 2023 to 2 Nov 2026: portfolio annualised volatility is 15.58%. Asset volatilities range
  from 12.72% (TLT) to 46.66% (NVDA). A separate numpy calculation, including `sqrt(w' * Cov * w)` for the portfolio,
  gives the same figures.

### Known issues
- Norton Antivirus blocks live yfinance downloads on this laptop with a certificate error, which yfinance reports
  as "possibly delisted". The workaround is in `docs/learning/stage1.md`, Part 4. Cached data is not affected.
- `requirements.txt` does not pin versions, as requested, so a future install may get newer packages.

### Open questions
1. The project is no longer backed up by OneDrive. It needs a private GitHub repo.
2. Is the git identity right? It was set for this repo only, as `Gabriel Pedras`.

## Stage 2: VaR, CVaR, maximum drawdown, Sharpe, Sortino (not started)
