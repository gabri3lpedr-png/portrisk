# Risk Score calibration

752 daily returns, 13 Dec 2023 to 11 Dec 2026. Risk-free rate 4%. Made by `scripts/calibrate_score.py`.

## Scores (0 = safest, 100 = riskiest)

| Portfolio | Volatility | VaR 95% (1 day) | Maximum drawdown | Sharpe ratio | Risk Score |
|---|---|---|---|---|---|
| Cash | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 60/40 (SPY, AGG) | 16.9 | 16.2 | 16.1 | 50.5 | 19.8 |
| S&P 500 (SPY) | 26.8 | 25.5 | 26.8 | 48.6 | 28.6 |
| Single tech stock (NVDA) | 86.4 | 75.7 | 67.9 | 47.3 | 73.7 |
| Bitcoin (BTC-USD) | 81.0 | 76.3 | 90.9 | 70.1 | 81.5 |
| Default portfolio | 27.4 | 24.3 | 25.2 | 36.5 | 26.7 |

Reference portfolios in the expected order: **yes**

## The metrics behind them

| Portfolio | Volatility | VaR 95% (1 day) | Maximum drawdown | Sharpe ratio |
|---|---|---|---|---|
| Cash | 0.00% | -0.02% | 0.00% | 0.00 |
| 60/40 (SPY, AGG) | 10.12% | 0.97% | 11.27% | 0.74 |
| S&P 500 (SPY) | 16.06% | 1.53% | 18.76% | 0.78 |
| Single tech stock (NVDA) | 51.87% | 4.54% | 47.53% | 0.82 |
| Bitcoin (BTC-USD) | 48.59% | 4.58% | 63.64% | 0.25 |
| Default portfolio | 16.43% | 1.46% | 17.66% | 1.09 |
