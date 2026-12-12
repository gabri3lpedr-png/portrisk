# Interview questions

Fifteen likely questions with short answers. Numbers are for the default portfolio, December 2023 to December 2026.
Say the answers in your own words, and have the code open while you practise.

**1. What does the project do?**
It takes a portfolio's tickers and weights, downloads daily prices, and measures how risky the portfolio has been. It
combines four metrics into one Risk Score out of 100, and a dashboard shows everything. The default portfolio scores 26.7,
against 28.6 for the S&P 500.

**2. What is VaR, in one sentence?**
A one-day 95% VaR of 1.46% means that on 95% of days in the sample, the portfolio did not lose more than 1.46%. It is not
the worst case: on the other 5% of days the loss was larger.

**3. Why did you also calculate CVaR?**
VaR says where the bad days start, not how bad they get. CVaR is the average loss on those days, here 2.27%. If one crash
day became twice as bad, VaR would not change, but CVaR would.

**4. Historical or parametric VaR: what is the difference, and which did you choose?**
Historical VaR reads the 5% quantile from the actual returns. Parametric VaR assumes a normal distribution and uses only
the mean and standard deviation. I use historical in the score, because real returns have more extreme days than a normal
distribution. Its weakness is that it only knows about crashes inside the sample.

**5. Why multiply volatility by the square root of 252?**
If daily returns are independent, variances add up, so a year's variance is 252 times a day's. Volatility is the square
root of variance, so it grows by the square root of 252. The independence part is an approximation, because volatile days
come in clusters.

**6. Why simple returns and not log returns?**
A portfolio's simple return is exactly the weighted average of its assets' simple returns. That is not true for log
returns. Log returns are handy for adding up over time, so the library offers them as an option.

**7. Why divide by n - 1 in the standard deviation?**
The mean is estimated from the same data, so the returns are slightly closer to it than to the true mean. Dividing by
n - 1 corrects that. With 752 days it hardly matters, but with 21 days it does.

**8. What is the difference between Sharpe and Sortino?**
Both divide the return above cash by risk. Sharpe uses all volatility, so it also punishes big gains. Sortino counts only
returns below the risk-free rate. The portfolio has a Sharpe of 1.09 and a Sortino of 1.64.

**9. How does the Risk Score work?**
Each metric goes on a 0 to 100 scale between two fixed points. For example, 0% volatility scores 0 and 60% scores 100. I
then take a weighted average: 30% each for volatility, VaR and maximum drawdown, and 10% for Sharpe.

**10. Why those weights? Are they not arbitrary?**
They are a judgement, and I say so in the documentation. The three risk measures look at risk from different sides and I
had no strong reason to favour one, so they are equal. Sharpe measures performance, so it gets only 10%. I checked the
result on five portfolios whose order I had set in advance, and they ranked correctly without any adjustment.

**11. How do you know your numbers are right?**
In three ways. I have 163 automated tests on small data that can be checked by hand. I compared six metrics with
FinanceToolkit, an independent library, and they match to at least 6 decimals. And for the 2020 crash, I get a 33.7%
drawdown for SPY, where the known figure is about 34%.

**12. How does diversification show up in your results?**
The assets' volatilities average 28.0% when weighted, but the portfolio's volatility is only 16.4%. The correlations are
well below 1, so the assets' moves partly cancel out. The covariance formula `w' * Cov * w` gives exactly the same 16.4% as
the portfolio's daily returns.

**13. What was a tricky bug or detail?**
Maximum drawdown. The growth series starts after the first day, so if day one is a loss, the loss itself becomes the first
peak and disappears. I put the starting value of 1 back in, and a test covers that case. Bitcoin was another one: it trades
at weekends, so I drop the weekend prices before calculating returns. That way Monday's return includes the weekend.

**14. What are the main limitations, and what would you improve?**
Everything is based on the past, the weights are judgements, and daily rebalancing at no cost is not realistic. Next I
would test the VaR out of sample: estimate it on one period and count how often later losses exceed it. If about 5% of
days do, the 95% VaR is doing its job.

**15. Did you use AI to build it?**
Be honest: yes, Claude Code wrote most of the code, and the git history says so. Then talk about what you did: you chose
the scope, the metrics, the score design and the checks, and you can explain any line. Make sure that is true before the
interview. Expect to be asked to open a file and walk through a function. `historical_cvar`, `drawdown`
and `sub_scores` are good ones to practise.
