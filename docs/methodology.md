# Methodology

How portrisk calculates each number, and why it does it that way. All example figures are for the default portfolio
(AAPL 20%, MSFT 20%, NVDA 15%, JPM 15%, XOM 10%, GLD 10%, TLT 10%) over 752 daily returns, from 13 December 2023 to
11 December 2026, with a 4% risk-free rate.

## Conventions

| Choice | What portrisk does | Why |
|---|---|---|
| Prices | Daily closes adjusted for dividends and splits | Otherwise a dividend or split looks like a loss |
| Returns | Simple, `P_t / P_(t-1) - 1` | The return of a portfolio is the weighted average of its assets' simple returns. This is not true for log returns |
| Rebalancing | Back to the target weights every day, at no cost | Keeps the weights constant, so the covariance formula is exact |
| Year | 252 trading days | Standard for US markets |
| Standard deviation | Divides by n - 1 (`ddof=1`) | The mean is estimated from the same sample, and dividing by n would slightly understate the spread |
| Risk-free rate | Annual rate compounded down: `(1 + rf)^(1/252) - 1` | 252 daily steps then give exactly the annual rate |
| Signs | VaR, CVaR and maximum drawdown are positive losses | For every risk measure, bigger means riskier |

## The metrics

| Metric | Formula | Default portfolio |
|---|---|---|
| Annualised volatility | `std(R) * sqrt(252)` | 16.43% |
| Historical VaR, 95%, 1 day | `-(5% quantile of R)` | 1.46% |
| Historical CVaR, 95%, 1 day | `-(average of the returns at or below that quantile)` | 2.27% |
| Normal (parametric) VaR, 95% | `-(mean(R) - 1.645 * std(R))` | 1.62% |
| Drawdown on day t | `V_t / (highest V so far) - 1`, where V is the growth of 1 unit | |
| Maximum drawdown | `-(lowest drawdown)` | 17.66% |
| Annualised return | `V_n^(252/n) - 1` | 22.69% |
| Sharpe ratio | `mean(R - rf) * 252 / (std(R) * sqrt(252))` | 1.09 |
| Sortino ratio | `mean(R - rf) * 252 / downside deviation` | 1.64 |
| Downside deviation | `sqrt(sum(min(R - rf, 0)^2) / n) * sqrt(252)` | |
| Beta | `cov(R, R_benchmark) / var(R_benchmark)` | 0.90 |
| Tracking error | `std(R - R_benchmark) * sqrt(252)` | 7.82% |
| Covariance | `sum((A - mean(A)) * (B - mean(B))) / (n - 1) * 252` | |
| Correlation | `cov(A, B) / (std(A) * std(B))` | |
| Portfolio variance | `w' * Cov * w` | 16.43% squared |

In the Sharpe, Sortino and downside rows, `rf` is the daily rate.

**VaR and CVaR.** VaR says where the worst 5% of days begin. CVaR is the average loss on those days. Two portfolios can
have the same VaR and very different crashes, and only CVaR shows the difference.

**Why historical VaR is the default.** It uses the returns as they were, with no assumption about their shape. The normal
version needs only a mean and a standard deviation, but real returns have more extreme days than a bell curve.

**Sharpe and Sortino.** Sharpe divides by all volatility, including large gains. Sortino divides only by shortfalls below
the risk-free rate. Both are 0 when there is no risk to divide by.

**Diversification.** The weighted average volatility of the seven assets is 28.0%, but the portfolio's is 16.4%. The
difference exists because the assets do not move together perfectly. `w' * Cov * w` captures this.

## The Risk Score

1. Calculate volatility, VaR (historical, 95%, one day), maximum drawdown and the Sharpe ratio.
2. Turn each into a sub-score on a straight line: `100 * (value - safest) / (riskiest - safest)`, limited to 0 to 100.
3. Take the weighted average.

| Metric | Scores 0 at | Scores 100 at | Weight |
|---|---|---|---|
| Annualised volatility | 0% | 60% | 30% |
| Historical VaR, 95%, 1 day | 0% | 6% | 30% |
| Maximum drawdown | 0% | 70% | 30% |
| Sharpe ratio | 2.0 or above | -0.5 or below | 10% |

**Why these end points.** Zero risk is a natural bottom for the first three. The tops are set near what a very risky
single asset reaches, so that ordinary portfolios spread out over the lower half and extreme ones still fit. Bitcoin
reached 48.6% volatility, 4.6% VaR and a 63.6% drawdown in this period.

**Why these weights.** Volatility, VaR and drawdown describe risk from three sides: typical moves, bad days and long
falls. There was no strong reason to favour one, so they are equal. Sharpe measures performance rather than risk, so it
gets only 10%. It separates risk that was paid for from risk that was not.

**One special case.** Returns that never change have a Sharpe ratio of 0 in portrisk, which would add 8 points. Cash is
not risky, so with zero volatility the Sharpe sub-score is set to 0.

**In words:** below 20 is low risk, below 40 moderate, below 60 high, and 60 or more very high. These limits are a
judgement too.

### Calibration

The score was run on five portfolios whose order of risk was decided beforehand. They came out in that order with the
original settings, so nothing was adjusted.

| Portfolio | Volatility | VaR | Max drawdown | Sharpe | Risk Score |
|---|---|---|---|---|---|
| Cash | 0.00% | -0.02% | 0.00% | 0.00 | **0.0** |
| 60/40 (SPY, AGG) | 10.12% | 0.97% | 11.27% | 0.74 | **19.8** |
| S&P 500 (SPY) | 16.06% | 1.53% | 18.76% | 0.78 | **28.6** |
| NVIDIA (NVDA) | 51.87% | 4.54% | 47.53% | 0.82 | **73.7** |
| Bitcoin (BTC-USD) | 48.59% | 4.58% | 63.64% | 0.25 | **81.5** |
| Default portfolio | 16.43% | 1.46% | 17.66% | 1.09 | **26.7** |

- NVIDIA was more volatile than Bitcoin in this period. Bitcoin still scores higher, because it fell further and paid
  less for its risk. With volatility alone, the order would have been different.
- The default portfolio is slightly more volatile than SPY but scores lower. Most of the gap comes from its better
  Sharpe ratio. Its VaR and drawdown are also a little smaller.
- Bitcoin trades every day, stocks do not. Its returns are measured between stock market days, so a weekend's move
  counts on Monday and the 252-day year stays correct.
- Five portfolios in one period is a sanity check. It does not prove that the score predicts future risk.

## Validation

| Check | Result |
|---|---|
| Same returns given to FinanceToolkit: volatility, VaR, CVaR, drawdown, Sharpe, Sortino | All match to at least 6 decimals |
| SPY drawdown, 19 February to 23 March 2020 | 33.72%, against a known fall of about 34% |
| Portfolio volatility from `w' * Cov * w` against the daily returns | Equal (16.43%) |

FinanceToolkit reports losses as negative numbers and daily rather than annual ratios, so its output was converted first.
The check covers the formulas. It does not check Yahoo's prices, because both libraries were given the same ones.

## Limitations

- **The square root of time.** Multiplying by `sqrt(252)` assumes that each day's return is independent of the day
  before. In reality, volatile days come in clusters, so annual figures are approximations.
- **Historical VaR only sees past crashes.** If the period had no crash, VaR will look low. With three years of data,
  the 99% VaR rests on about eight days.
- **VaR is not a worst case.** On 5% of days the loss is larger, possibly much larger.
- **Sharpe is not a risk measure.** A strong past return lowers the Risk Score a little, though it makes nothing safer.
- **Fixed weights and end points.** They are judgements, and another analyst could defend different ones. Volatility, VaR
  and drawdown also overlap, so the score partly counts the same thing three times.
- **Daily rebalancing at no cost** is not how real portfolios work. Without it, winners grow and the weights drift.
- **Correlations change.** They often rise in a crash, which is when diversification is needed most.
- **Data quality.** yfinance is an unofficial source. Prices can be revised, missing or wrong.
