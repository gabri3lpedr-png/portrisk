# portrisk

**Live app:** https://portrisk-kr5rsvrw2pzvfctrwt4fsz.streamlit.app/

portrisk is a Python library that measures the risk of an investment portfolio from its price history. A Streamlit
dashboard on top of it shows the results, including a single Risk Score from 0 (safest) to 100 (riskiest).

![The dashboard, showing a Risk Score of 26.7 for the default portfolio](docs/dashboard.png)

## Features

- Daily prices from Yahoo Finance, saved locally so each request is downloaded only once
- Volatility, VaR and CVaR (historical and normal-distribution), and maximum drawdown
- Annualised return, Sharpe ratio, Sortino ratio, beta and tracking error against a benchmark
- Correlation and covariance matrices, and portfolio volatility from the covariance matrix
- A Risk Score checked against five reference portfolios
- A dashboard with editable weights, seven charts and an Excel download
- Two preset portfolios to compare: a diversified sample (the default) and Energy transition

## Install and run

You need Python 3.11 or newer. On Windows, from the project folder:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

| To | Run |
|---|---|
| Open the dashboard | `streamlit run app/streamlit_app.py` |
| Run the tests (no internet needed) | `pytest` |
| Rebuild the calibration table | `python scripts/calibrate_score.py` |

The library also works on its own:

```python
from portrisk.data import load_prices
from portrisk.returns import portfolio_returns, simple_returns
from portrisk.score import risk_score

prices = load_prices(["SPY", "AGG"], "2023-12-12", "2026-12-12")
returns = portfolio_returns(simple_returns(prices), {"SPY": 0.6, "AGG": 0.4})
print(risk_score(returns))  # about 19.8
```

## Project structure

```
src/portrisk/
  data.py          download and save prices, check weights
  returns.py       simple, log, portfolio and cumulative returns
  risk.py          volatility, VaR, CVaR, drawdown
  performance.py   Sharpe, Sortino, beta, tracking error, benchmark table
  matrices.py      correlation, covariance, portfolio variance
  score.py         Risk Score
app/               Streamlit dashboard and its charts
scripts/           calibration of the Risk Score
notebooks/         demo, and validation against FinanceToolkit
tests/             tests on small made-up data
docs/              methodology, calibration results, interview notes
```

## How the Risk Score works

Each metric becomes a sub-score from 0 to 100, on a straight line between two fixed values. The score is their
weighted average.

| Metric | Scores 0 at | Scores 100 at | Weight |
|---|---|---|---|
| Annualised volatility | 0% | 60% | 30% |
| One-day historical VaR, 95% | 0% | 6% | 30% |
| Maximum drawdown | 0% | 70% | 30% |
| Sharpe ratio | 2.0 or above | -0.5 or below | 10% |

Scores for December 2023 to December 2026:

| Cash | 60/40 | S&P 500 | NVIDIA | Bitcoin |
|---|---|---|---|---|
| 0.0 | 19.8 | 28.6 | 73.7 | 81.5 |

[docs/methodology.md](docs/methodology.md) explains every formula and choice.
[docs/calibration.md](docs/calibration.md) has the full results.

## Validation

Given the same daily returns, volatility, VaR, CVaR, maximum drawdown, Sharpe and Sortino all match the independent
[FinanceToolkit](https://github.com/JerBouma/FinanceToolkit) library to at least 6 decimal places. The maximum drawdown
for SPY in the 2020 COVID crash comes out at 33.7%, in line with the known fall of about 34%. See
[notebooks/validation.ipynb](notebooks/validation.ipynb).

## Limitations

- Every figure describes the past. A risk that did not happen in the chosen period does not show up.
- The score's weights and end points are judgements, not statistical estimates.
- Portfolios are assumed to be rebalanced every day at no cost.
- Yahoo Finance data is free and unofficial, and can contain errors.

This is a learning project, not investment advice.

## Licence

[MIT](LICENSE)
