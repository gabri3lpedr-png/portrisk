# portrisk — project rules for Claude Code

## What this project is
A small Python library for portfolio risk analysis plus a Streamlit dashboard on top of it.
The library calculates returns, volatility, VaR, CVaR, maximum drawdown, Sharpe ratio, and
correlation and covariance matrices. A scoring module turns four metrics (VaR, volatility,
maximum drawdown, Sharpe) into a single Risk Score out of 100.

Owner: a first-year finance student building this for his CV. This is his FIRST Python project.
He must be able to explain every line in an interview. Code quality matters more than feature count.

## Teaching rules (most important)
- Build Stages 2 to 6 in one run. Do not stop between stages unless a step needs the owner
  (a decision, a login, or a failure you cannot fix).
- Every function gets a docstring with: what it does in plain English, the formula, parameters,
  return value, and one tiny example.
- Comments explain WHY, not what. Assume the reader knows basic Python but not pandas or finance maths.
- Prefer readable over clever. No one-liners that hide logic. Short functions (under ~25 lines).
- No more per-stage learning notes. The docstrings do that job.
- Commit at the end of every stage and update `PROGRESS.md` (what was built, test status, open
  questions), so work can resume if the session ends.

## Structure
```
portrisk/
├── src/portrisk/
│   ├── __init__.py
│   ├── data.py          # download + cache prices
│   ├── returns.py       # simple, log, portfolio, cumulative returns
│   ├── risk.py          # volatility, rolling vol, VaR, CVaR, drawdown
│   ├── performance.py   # Sharpe, Sortino, benchmark comparison
│   ├── matrices.py      # correlation, covariance, portfolio variance
│   └── score.py         # Risk Score out of 100
├── app/
│   ├── streamlit_app.py # page layout and inputs
│   ├── charts.py        # plotly charts
│   ├── presets.py       # ready-made portfolios
│   └── style.css        # look of the page, beyond .streamlit/config.toml
├── scripts/calibrate_score.py
├── notebooks/           # demo.ipynb, validation.ipynb
├── tests/
├── docs/                # methodology, calibration, interview prep, learning/
├── data/cache/          # gitignored
├── pyproject.toml
├── requirements.txt
├── README.md
├── CLAUDE.md
└── PROGRESS.md
```

## Conventions
- Python 3.11+. Type hints on every function.
- Core libraries: pandas, numpy, scipy, yfinance, pytest. Streamlit and plotly for the app only.
- Prices: daily adjusted closes from yfinance (`auto_adjust=True`), cached locally as CSV.
- Returns: simple returns by default. Log returns available as an option.
- Annualisation: 252 trading days. Volatility uses sample standard deviation (ddof=1).
- Library functions are pure: take pandas Series/DataFrames, return numbers or pandas objects.
  No downloading, printing or plotting inside metric functions.
- Tests never touch the network. Use small synthetic data with hand-checkable answers.
- Validate against FinanceToolkit only as an answer key in a separate notebook, never as a dependency
  of the library.

## Example portfolio (default)
AAPL 0.20, MSFT 0.20, NVDA 0.15, JPM 0.15, XOM 0.10, GLD 0.10, TLT 0.10
Benchmark: SPY. Lookback: 3 years. Risk-free rate: user input, default 0.04 annual.

## Stages
1. Setup, data, returns, volatility
2. VaR, CVaR, maximum drawdown, Sharpe, Sortino
3. Correlation, covariance, portfolio variance, validation notebook vs FinanceToolkit
4. Risk Score: sub-scores, weights, calibration on reference portfolios
5. Streamlit dashboard and deployment
6. README, methodology note, polish

## Git
- Commit at the end of every stage with a clear message, e.g. "Stage 1: data loading, returns, volatility".
- Never commit data/cache or virtual environments.
