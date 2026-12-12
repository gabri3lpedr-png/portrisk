# Stage 2 learning note: VaR, CVaR, maximum drawdown, Sharpe, Sortino

Read this with `src/portrisk/risk.py` and `src/portrisk/performance.py` open beside it. Stage 1's note covers the
basics (functions, Series vs DataFrame, `.std()`). This note only explains what is new.

> **Updated in December 2026.** Two conventions changed after this note was first written. The risk-free rate is now
> turned into a daily rate by compounding, `(1 + 0.04) ** (1 / 252) - 1`, instead of dividing by 252. Sharpe and Sortino
> are now 0, not `NaN`, when there is no risk to divide by. The text and code below describe the new version. The
> results in Part 4 are from 5 Nov 2026 and used the old one, which changes the Sharpe ratios by less than 0.01.

**What Stage 2 does, in one sentence:** it answers "how bad can a day get?" (VaR, CVaR), "what was the worst fall?"
(maximum drawdown) and "was the return worth the risk?" (Sharpe, Sortino), for each asset, the portfolio and SPY.

```
daily returns ──┬──> historical_var / historical_cvar     how bad is a bad day?
                ├──> parametric_var / parametric_cvar     the same, assuming a bell curve
                ├──> drawdown ──> max_drawdown            worst fall from a high
                ├──> annualised_return                    yearly growth rate
                ├──> sharpe_ratio / sortino_ratio         return per unit of risk
                └──> benchmark_comparison                 all of the above, portfolio vs SPY
```

---

## Part 1: The concepts

### One rule for signs
Every single-number risk measure in this project is reported so that **a bigger number means more risk**, just like
volatility. So VaR, CVaR and maximum drawdown are *positive losses*: a VaR of `0.02` means "a 2% loss". The
day-by-day `drawdown` series is the only exception. It is a line to plot, so it sits below zero.

Libraries disagree about this (some report VaR as `-0.02`), so say which convention you use whenever you quote a number.
In an interview: *"I report losses as positive numbers so that every risk measure points the same way. That matters
in Stage 4, when they are combined into one score."*

### Value at Risk (VaR)
"On 95% of days, the loss was no worse than X." X is the VaR at 95% confidence, for one day.

Line up all past daily returns from worst to best and walk in 5% from the bad end. The return you land on is the
**cutoff**; the VaR is that return with its sign flipped. With 752 days, 5% is about 38 days, so VaR is roughly
the 38th-worst day.

VaR's weakness: it says where the bad days *start*, and nothing about how bad they get beyond that point.

### Conditional VaR (CVaR), also called Expected Shortfall
"On the worst 5% of days, the *average* loss was Y." It looks past the cutoff, so a crash raises CVaR even when it
does not move VaR at all. CVaR is always at least as large as VaR at the same confidence.

### Historical vs parametric (normal) methods
- **Historical** uses the actual past returns. No assumption about their shape. Crashes count in full.
- **Parametric** assumes returns follow a normal ("bell") curve and uses only two numbers: the mean and standard
  deviation. Clean formula, but real markets have more extreme days than a bell curve predicts ("fat tails").

Comparing the two is the interesting part. See Part 3.

### Quantile
The value below which a given share of the data falls. The 0.05 quantile is the value with 5% of observations at or below it.
When the position falls between two data points, pandas draws a straight line between them (*linear interpolation*):

```
returns sorted:     -0.04   -0.02   0.00   0.02   0.04
position:             0       1      2      3      4
0.10 quantile:   position 0.10 * (5 - 1) = 0.4  ->  -0.04 + 0.4 * (0.02) = -0.032
```

### The normal curve: `norm.ppf` and `norm.pdf` (from scipy)
- `norm.ppf(0.05)` works *backwards from an area to a point*: "where on the standard bell curve has 5% of the area
  to its left?" Answer: `-1.645`. So on a normal curve, a 5%-worst day is 1.645 standard deviations below the mean.
- `norm.pdf(z)` is the *height* of the bell curve at point `z`. It appears in the parametric CVaR formula. For 95%,
  `pdf(-1.645) / 0.05 = 2.063`, meaning the average of the worst 5% is 2.063 standard deviations below the mean.

### Drawdown and maximum drawdown
Drawdown on a day = how far you are below the highest value you have reached so far. Maximum drawdown = the deepest
of those, over the whole period. It answers the question investors feel most: "what is the most I would have lost
if I had bought at the worst moment?"

Losses compound, so two 10% falls in a row are a 19% drawdown, not 20%: `1 - 0.9 * 0.9 = 0.19`.

### Annualised return (CAGR)
The steady yearly growth rate that would turn 1 unit into the same final amount. If 1 unit grows to `V` over `n`
days, the yearly rate is `V ** (252 / n) - 1`. `252 / n` is how many of those stretches fit into one year.

### Sharpe ratio
Return above cash, per unit of volatility:

```
Sharpe = (average annual return - risk-free rate) / annual volatility
```

"Above cash" matters: if cash pays 4%, a fund earning 4% added nothing. A Sharpe of 1 means one percentage point of
extra return for each point of volatility. Below 0 means cash did better.

### Sortino ratio and downside deviation
Volatility counts big *gains* as risk, which nobody minds. Sortino swaps volatility for **downside deviation**, which only
counts returns that fall short of a target (here, the risk-free rate).

```
downside deviation = sqrt( sum of (shortfall below target)^2 / n )
```

Two details that are easy to get wrong, and good interview answers:
1. `n` is the number of **all** days, not only the bad ones. Days that beat the target count as zero shortfall.
2. It divides by `n`, not `n - 1`. Volatility uses `n - 1` because the mean is estimated from the same data. Here the
   target is fixed in advance, so nothing is estimated and no correction is needed.

### Why 0 instead of infinity
If returns never vary, volatility is 0 and Sharpe would be "divide by zero", which is infinity. Infinity would look
like a perfect score. No risk was taken, so no reward for risk was earned, and the code returns 0. Having no data at
all is different: the code then returns `NaN` ("not a number"), so VaR of an empty series is "unknown", not "0% risk".

---

## Part 2: The Python and pandas used for the first time

| Tool | What it does | Example |
|---|---|---|
| `.quantile(q)` | Value with share `q` of the data at or below it. Skips `NaN`. | `returns.quantile(0.05)` |
| `returns <= cutoff` | Compares every value, giving `True`/`False` for each | `[-0.1, 0.1] <= 0` gives `[True, False]` |
| `.where(condition)` | Keeps values where the condition is `True`, puts `NaN` elsewhere | keeps only the worst days |
| `.cummax()` | Running maximum: the highest value so far, at each row | `[1, 3, 2]` gives `[1, 3, 3]` |
| `.clip(lower=..., upper=...)` | Raises values below `lower` / lowers values above `upper` | `[-1, 2].clip(upper=0)` gives `[-1, 0]` |
| `.prod()` | Multiplies all values together. Skips `NaN`. | `[1.1, 1.1]` gives `1.21` |
| `.count()` | Number of values that are *not* missing | `[0.1, NaN]` gives `1` |
| `.apply(func, key=value)` | Runs `func` on each column of a DataFrame, passing extra settings through | `returns.apply(sharpe_ratio, periods=252)` |
| `.idxmin()` | The *label* (here, the date) of the smallest value | date of the deepest drawdown |
| `pd.concat({...}, axis=1, join="inner")` | Puts Series side by side as columns, keeping only shared dates | portfolio next to SPY |
| `.dropna()` | Removes rows with any missing value | |
| `.T` | Transposes a table: rows become columns | |
| `isinstance(x, pd.DataFrame)` | `True` if `x` is a DataFrame | chooses the per-column path |
| `float("nan")`, `pd.isna(x)` | Make a missing number; test for one | |
| `0 < confidence < 1` | Chained comparison: both conditions at once | |
| `raise ValueError(...)` | Stop with an error message, rather than return a wrong answer | |
| `round(x, 10)` | Round to 10 decimal places | `round(0.19999999999999996, 10)` gives `0.2` |
| `x ** y` | `x` to the power of `y` | `1.1 ** 2` gives `1.21` |
| `_ZERO_RISK = 1e-12` | A *constant*: a value set once at the top of a file. `1e-12` means 0.000000000001 | |

**Functions that call themselves.** `annualised_return`, `sharpe_ratio` and `sortino_ratio` start with:

```python
if isinstance(returns, pd.DataFrame):
    return returns.apply(sharpe_ratio, risk_free_rate=risk_free_rate, periods=periods)
```

If given a whole table, the function hands each column (a Series) back to *itself*. Each of those calls skips the
`if`, because a column is not a DataFrame, and does the real work. This keeps one copy of the logic, and it means
one riskless asset in a table gets 0 without spoiling the other columns.

In tests, `Callable` (from `collections.abc`) is the type hint for "a function", and stacking two
`@pytest.mark.parametrize` lines runs the test for every *combination*: 4 functions times 4 bad inputs = 16 tests.

---

## Part 3: Every function, line by line

### `risk.py`

#### `_tail_probability`
A helper shared by all four VaR and CVaR functions, so the checking is written once.

```python
if not 0 < confidence < 1:
    raise ValueError(f"confidence must be between 0 and 1, e.g. 0.95, not {confidence}")
```
Typing `95` instead of `0.95` is an easy slip. Without this, the function would return a meaningless number. An error
is better than a wrong answer.

```python
return round(1 - confidence, 10)
```
Computers store decimals in binary, approximately. `1 - 0.8` comes out as `0.19999999999999996`, not `0.2`. With 11
returns, that tiny error moves the cutoff just off the third-worst day, and CVaR then leaves that day out: you get
0.045 instead of the correct 0.04. Rounding to 10 decimals removes the error. A test checks exactly this case.

#### `historical_var`
```python
tail = _tail_probability(confidence)
cutoff = returns.quantile(tail)
return -cutoff
```
1. Turn 0.95 into 0.05.
2. Find the return with 5% of days at or below it. `.quantile` skips missing days, so a gap is not treated as a 0% return.
3. The cutoff is a return such as `-0.02`. Flipping the sign reports it as a loss, `0.02`.

For a DataFrame, `.quantile` works per column, so you get one VaR per asset. If even the cutoff day was a gain, the VaR is
negative. That is honest, so the code does not hide it by rounding up to 0.

#### `historical_cvar`
```python
tail = _tail_probability(confidence)
cutoff = returns.quantile(tail)
worst_days = returns.where(returns <= cutoff)
return -worst_days.mean()
```
The first two lines are the same as VaR. Then `returns <= cutoff` marks each day `True` if it is at or below the cutoff,
and `.where` keeps those days and blanks the rest with `NaN`. `.mean()` skips `NaN`, so it averages only the worst days.

`<=` rather than `<` matters: the cutoff day itself belongs in the tail. A test fails if you change it.

For a DataFrame, `cutoff` is a Series (one cutoff per asset), and pandas compares each column with its own cutoff by matching labels.

#### `parametric_var`
```python
tail = _tail_probability(confidence)
z = norm.ppf(tail)
cutoff = returns.mean() + z * returns.std(ddof=1)
return -cutoff
```
`z` is `-1.645` for 95%. The cutoff is "mean, minus 1.645 standard deviations". The sign flip makes it a loss, as before.

#### `parametric_cvar`
```python
tail = _tail_probability(confidence)
z = norm.ppf(tail)
tail_average = returns.mean() - returns.std(ddof=1) * norm.pdf(z) / tail
return -tail_average
```
On a normal curve, the average of the worst 5% lies `pdf(z) / 0.05 = 2.063` standard deviations below the mean. That
is a known result about the normal curve, so no simulation is needed. Compare: VaR is 1.645 standard deviations
down, CVaR is 2.063. CVaR is deeper because it averages everything beyond the cutoff.

#### `drawdown`
```python
wealth = cumulative_returns(returns)
peak = wealth.cummax().clip(lower=1.0)
return wealth / peak - 1
```
1. Grow 1 unit of money through the returns (from Stage 1).
2. `.cummax()` keeps a running record of the highest value so far.
3. **The trap:** `cumulative_returns` starts *after* the first day, so the starting value 1 is not in it. If day one is
   a 10% loss, wealth starts at 0.90, and `cummax` would treat 0.90 as the first peak, so that loss would never count.
   `.clip(lower=1.0)` raises any peak below 1 back up to 1, putting the starting value back. Remove it and four
   tests fail.
4. `wealth / peak - 1` is the percentage below the peak: 0 at a new high, negative below it.

#### `max_drawdown`
```python
return abs(drawdown(returns).min())
```
`.min()` finds the deepest point, e.g. `-0.20`. `abs()` turns it into `0.20`, a positive loss like VaR and CVaR. It also
avoids printing `-0.0` when nothing was lost (`-0.0` is a real thing computers can store).

### `performance.py`

#### `_ZERO_RISK` and `_safe_ratio`
```python
_ZERO_RISK = 1e-12
```
Returns that never change *should* have a volatility of exactly 0, but approximate decimals can give something like
`1e-17` instead. Anything below `1e-12` is treated as zero. Real daily volatility is near `0.01`, far above this.

```python
if pd.isna(risk):
    return float("nan")
if risk < _ZERO_RISK:
    return 0.0
return float(reward / risk)
```
Unknown risk gives "unknown". No risk gives 0. Otherwise divide. `float(...)` makes sure a plain number comes back.

#### `annualised_return`
```python
if isinstance(returns, pd.DataFrame):
    return returns.apply(annualised_return, periods=periods)
```
Per-column path, explained in Part 2.

```python
n = returns.count()
if n == 0:
    return float("nan")
```
`.count()` skips missing days, so a gap is not counted as time passing. With no data, return "unknown". Without this
check, Python would compute `1 ** infinity = 1` and report a confident 0% return.

```python
growth = (1 + returns).prod()
return growth ** (periods / n) - 1
```
Multiply all the `(1 + R)` together to get the final value of 1 unit, then scale it to one year.

#### `sharpe_ratio`
```python
annual_excess = (returns.mean() - _daily_rate(risk_free_rate, periods)) * periods
annual_vol = volatility(returns, periods=periods)
return _safe_ratio(annual_excess, annual_vol)
```
Average daily return above cash, times 252, divided by Stage 1's annualised volatility.

**Why the simple average and not `annualised_return`?** The Sharpe ratio compares the mean and the standard deviation
*of the same daily returns*. The compound rate is a different quantity: it is lower than the simple average whenever returns vary
("volatility drag"). The demo table shows the compound rate because that is what an investor actually earned. Both
are correct for their purpose. Know which one you are quoting.

#### `downside_deviation`
```python
target = _daily_rate(annual_target, periods)
shortfall = (returns - target).clip(upper=0)
deviation = np.sqrt((shortfall**2).mean())
```
1. Turn a 4% yearly target into a daily one, `1.04 ** (1 / 252) - 1`, which compounds back to exactly 4%.
2. `.clip(upper=0)` turns every return that beat the target into 0, leaving only shortfalls. Those days are *kept* as
   zeros, so they still count in `n`. A common mistake is to drop them, which divides by too few days and
   exaggerates the downside. A test catches that mistake.
3. Square, average over **all** days (`.mean()` divides by `n`), square root.

```python
if annualise:
    deviation = deviation * np.sqrt(periods)
return deviation
```
Same square-root-of-time scaling as volatility.

#### `sortino_ratio`
```python
annual_excess = (returns.mean() - _daily_rate(risk_free_rate, periods)) * periods
annual_downside = downside_deviation(returns, annual_target=risk_free_rate, periods=periods)
return _safe_ratio(annual_excess, annual_downside)
```
Identical to Sharpe except the bottom line: downside deviation, with cash as the target.

#### `benchmark_comparison`
```python
both = pd.concat(
    {"Portfolio": portfolio, "Benchmark": benchmark}, axis=1, join="inner"
).dropna()
```
Puts the two return series side by side as columns. `join="inner"` keeps only dates both have; `.dropna()` removes
dates where either is missing. A fair comparison must cover exactly the same days.

```python
rows = {
    "Annualised return": annualised_return(both, periods),
    ...
}
return pd.DataFrame(rows).T
```
Because `both` is a two-column table, each function returns a Series with one value for `Portfolio` and one for
`Benchmark`. `pd.DataFrame(rows)` builds one row per asset; `.T` flips it so there is one row per measure, which
reads better.

---

## Part 4: What the real data showed

From `notebooks/demo.ipynb`, 752 trading days from 6 Nov 2023 to 5 Nov 2026, risk-free rate 4%. Every figure below was
also recomputed separately with plain numpy, and they match exactly.

| | Hist VaR 95% | Normal VaR 95% | Hist CVaR 95% | Max drawdown | Sharpe | Sortino |
|---|---|---|---|---|---|---|
| NVDA | 4.28% | 4.64% | 6.40% | 36.88% | 1.14 | 1.70 |
| MSFT | 2.45% | 2.68% | 3.52% | 34.50% | 0.52 | 0.80 |
| AAPL | 2.51% | 2.69% | 3.82% | 33.36% | 0.81 | 1.22 |
| GLD | 2.04% | 2.15% | 3.30% | 28.26% | 1.03 | 1.43 |
| JPM | 2.13% | 2.28% | 3.56% | 24.42% | 1.26 | 1.81 |
| XOM | 2.41% | 2.35% | 3.44% | 20.11% | 0.72 | 1.02 |
| TLT | 1.28% | 1.30% | 1.76% | 16.92% | -0.09 | -0.12 |
| **Portfolio** | **1.41%** | **1.52%** | **2.14%** | **17.66%** | **1.49** | **2.27** |

| | Portfolio | SPY |
|---|---|---|
| Annualised return | 29.91% | 20.50% |
| Volatility | 15.73% | 15.43% |
| Sharpe ratio | 1.49 | 1.03 |
| Sortino ratio | 2.27 | 1.50 |
| Maximum drawdown | 17.66% | 18.76% |
| Historical VaR (95%, 1 day) | 1.41% | 1.44% |

What to notice:

1. **Fat tails show up in CVaR, not VaR.** The normal curve gives a *higher* VaR than history for most assets, which
   seems to say "the bell curve is cautious". But the historical CVaR of the portfolio (2.14%) is above the normal
   CVaR (1.94%). The bad days that pass the cutoff were worse than a bell curve expects. Reporting only VaR would
   hide this.
2. **The portfolio's Sharpe ratio (1.49) beats every single asset in it.** Its return is an average of theirs, but its
   volatility is far below their average: diversification, as in Stage 1.
3. **TLT has a negative Sharpe ratio.** Long-dated Treasury bonds earned less than 4% cash over this period. It still
   helps the portfolio, because it tends to move differently from the stocks. Stage 3 measures that with correlation.
4. **The deepest point was 8 April 2025**, 17.66% below the previous high, during the April 2025 tariff sell-off.
5. **Against SPY**, the portfolio earned more with almost the same volatility and a slightly smaller drawdown. That
   was also a period when NVDA, one of the 7 holdings, did exceptionally well. Three years is a short sample, so do not
   read it as proof that the portfolio is better.

---

## Part 5: Try this

Run these in a Python session (`.venv\Scripts\activate`, then `python`). None of them use the internet.

**1. Check a drawdown by hand.** Prices `[50, 60, 45, 54]`. On paper: work out the three returns, the growth of 1 unit,
the drawdown on each day, and the maximum drawdown. Then:

```python
import pandas as pd
from portrisk.returns import simple_returns
from portrisk.risk import drawdown, max_drawdown

returns = simple_returns(pd.Series([50.0, 60.0, 45.0, 54.0]))
print(drawdown(returns))
print(max_drawdown(returns))
```

The price recovered from 45 to 54, a gain of 20%. Why is the last drawdown still negative?

**2. Break the code on purpose.** In `src/portrisk/risk.py`, inside `drawdown`, change
`wealth.cummax().clip(lower=1.0)` to `wealth.cummax()`. Run `pytest`. Four tests should fail. Read
`test_drawdown_counts_a_loss_on_the_first_day` and explain in one sentence why it now gets the wrong answer. Change
the line back and confirm that everything passes.

**3. See what VaR misses.** Build 100 calm days, then add one crash:

```python
import pandas as pd
from portrisk.risk import historical_var, historical_cvar, parametric_var

calm = pd.Series([0.01, -0.01] * 50)
crash = calm.copy()
crash.iloc[60] = -0.15

for f in (historical_var, historical_cvar, parametric_var):
    print(f.__name__, round(f(calm), 4), round(f(crash), 4))
```

Before running it, predict which of the three numbers will change. Then explain: why does one of them not move at all,
and why does the parametric VaR jump so much even though only one day changed? Which measure would you trust most
for a portfolio that sells insurance against crashes?
