# Stage 1 learning note: setup, data, returns, volatility

This note assumes you are new to Python. Read it with the code open beside it. The goal is
that you can explain every line in an interview without looking.

**What Stage 1 does, in one sentence:** it downloads prices, turns them into daily returns, combines
those into a portfolio return, and measures how much those returns move around (volatility).

```
prices  ->  simple_returns  ->  portfolio_returns  ->  volatility
```

---

## Part 1: The concepts

### Virtual environment
A private folder (`.venv`) holding the exact packages this project uses. Without it, every project
on your laptop shares one set of packages, and upgrading a package for one project can break another.

Run `.venv\Scripts\activate` in a terminal to use it. `(.venv)` appears in your prompt. If you later
see `ModuleNotFoundError`, the usual cause is that you forgot this step.

`.venv` is not committed to git because it is large and specific to your machine. Anyone can rebuild
it from `requirements.txt`.

`pip install -e .` tells Python "the `riskgauge` package lives in `src/`". The `-e` means *editable*:
your code changes take effect straight away, with no reinstalling.

### Imports
Python starts with few tools. `import` brings in more.

```python
import numpy as np                          # load numpy and call it "np" for short
import pandas as pd                         # the same for pandas
from pathlib import Path                    # take just one thing out of a module
from riskgauge.data import validate_weights # the same, from our own code
```

### Functions
A named, reusable block of code. It takes inputs (*parameters*) and gives back an output (`return`).

```python
def add_one(number):
    return number + 1
```

A parameter with `=` has a default value. You can leave it out when calling the function. In
`volatility(returns, annualise=True, periods=252)`, calling `volatility(returns)` uses both defaults.

A function whose name starts with `_`, like `_cache_path`, is a helper. The underscore is a convention
that means "only used inside this file".

### Type hints
Labels saying what type of data goes in and comes out.

```python
def validate_weights(weights: dict[str, float]) -> pd.Series:
```

This reads: "`weights` is a dictionary from text to decimal numbers, and the function returns a pandas
Series". Python does not enforce hints. They exist for human readers and for your editor. The symbol
`|` means "or", so `pd.Series | pd.DataFrame` means "either of these".

### Dictionaries
A lookup table of key and value pairs.

```python
weights = {"AAPL": 0.6, "MSFT": 0.4}
weights["AAPL"]    # gives 0.6
```

### pandas Series vs DataFrame
- A **Series** is one labelled column: one asset's prices, each labelled by date.
- A **DataFrame** is a table: one column per asset, one row per date. Each column is a Series.

The labels are called the **index**. They matter because pandas lines data up *by label*, not by position.
So `returns * weights` multiplies AAPL's column by AAPL's weight, whatever order the columns are in.

`NaN` ("not a number") is how pandas marks a missing value.

### `.pct_change()`
Calculates each value's percentage change from the previous row.

```
prices:        100    110    99
pct_change:    NaN   0.10  -0.10
```

The first value is `NaN` because there is no earlier price to compare it with.

### `.std()`
Calculates the standard deviation: how far values typically are from their average. We pass `ddof=1`,
which divides by `n - 1` rather than `n`. This is the *sample* standard deviation. We only have a
sample of history, and its average is estimated from that same data, so dividing by `n` would come
out slightly too low.

### `.rolling()`
Creates a window that slides along the data. With `window=2`:

```
returns:              0.01   0.03   0.03
window each day:       -    [.01,.03]  [.03,.03]
rolling std:          NaN   0.0141   0.0
```

`.rolling(21)` does nothing alone. It sets up the window, and `.std()` says what to calculate in it.

### Why we annualise with sqrt(252)
People quote volatility per year, so that it can be compared across assets. A year has about 252
trading days.

If daily returns are independent of each other, *variance* adds up over time, so a year's variance
is 252 times a day's variance. Volatility is the square root of variance, so:

```
annual vol = daily vol * sqrt(252)
```

For example, 1% daily volatility is `0.01 * sqrt(252)`, about 15.87% a year. We do **not** multiply by
252. Be ready to say in an interview that this rests on the independence assumption, which is only
approximately true for real markets.

### What pytest does
pytest finds files named `test_*.py`, runs every function named `test_*`, and reports which ones
failed. A test sets up a small input, calls your function and uses `assert` to check the answer.

```python
def test_simple_returns_series() -> None:
    prices = pd.Series([100.0, 110.0, 99.0])
    assert list(simple_returns(prices)) == pytest.approx([0.10, -0.10])
```

Run it with `pytest`, or `pytest -v` to list each test.

- **`pytest.approx`** allows for tiny rounding errors. Computers store decimals approximately.
- **`pytest.raises(ValueError)`** passes only if the code inside it raises that error.
- **`@pytest.mark.parametrize`** runs the same test once for each input in a list.
- **`monkeypatch`** temporarily swaps something for a fake. We replace `yf.download`, so tests never
  use the internet and always give the same result.
- **`tmp_path`** gives each test an empty temporary folder, so tests never touch your real cache.

---

## Part 2: Every function, line by line

### `data.py`

#### `_cache_path`
Decides the file name for a set of tickers and dates.

```python
ticker_part = "_".join(sorted(tickers))
```
`sorted` puts the tickers in alphabetical order. `"_".join(...)` glues them together with underscores, so
`["MSFT", "AAPL"]` becomes `"AAPL_MSFT"`. Sorting means both orderings use the same file.

```python
return Path(cache_dir) / f"{ticker_part}_{start}_{end}.csv"
```
`Path(...)` turns text into a file path object, and `/` joins path parts. The `f"..."` is an **f-string**:
anything inside `{}` is replaced by its value.

#### `_download_prices`
Fetches the data from Yahoo Finance.

```python
raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
```
Downloads the prices. `auto_adjust=True` adjusts past prices for dividends and splits, so a 2-for-1 split
does not look like a 50% crash. `progress=False` hides the progress bar. Note that yfinance *excludes* the
`end` date.

```python
if raw.empty:
    raise ValueError(f"No data downloaded for {tickers}. Check the tickers and your connection.")
```
`raise` stops the function with an error. This matters because yfinance only prints a warning when a
download fails, and carries on. Without this check, we would save an empty file into the cache.

```python
prices = raw["Close"].dropna(how="all")
```
yfinance returns Open, High, Low, Close and Volume for each ticker. We keep only Close. `dropna(how="all")`
removes rows where *every* price is missing. A row with only some prices missing stays.

```python
missing = [t for t in tickers if t not in prices.columns or prices[t].isna().all()]
```
This is a **list comprehension**, a short way to build a list. It reads: "give me each ticker `t` that has
no column, or whose column is entirely missing". This catches one bad ticker among several good ones.

```python
if missing:
    raise ValueError(f"No prices downloaded for {missing}. Check the tickers and your connection.")
return prices
```
A non-empty list counts as true, so this raises an error if anything is missing. Otherwise it returns the table.

#### `load_prices`
The function you actually call. It checks the cache first and only downloads if it must.

```python
path = _cache_path(tickers, start, end, cache_dir)
```
Works out the file name for this request.

```python
if not path.exists():
    prices = _download_prices(tickers, start, end)
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path)
```
If there is no file yet, download the prices and save them. `path.parent` is the folder. `mkdir` creates it,
`parents=True` also creates any folders above it, and `exist_ok=True` means "no error if it already exists".

```python
prices = pd.read_csv(path, index_col=0, parse_dates=True)
```
Reads the CSV. `index_col=0` makes the first column the index, and `parse_dates=True` turns the text into real
dates. We read the file even after a fresh download, so both routes give exactly the same result.

```python
return prices[tickers]
```
Selecting with a list returns those columns in that order, so you get the order you asked for.

#### `validate_weights`
Rejects a bad portfolio before it can produce a wrong answer.

```python
series = pd.Series(weights, dtype=float)
```
Converts the dictionary to a Series. The keys become the index, and `dtype=float` makes the values decimals.

```python
if series.isna().any():
    raise ValueError(f"Weights must not be missing: {weights}")
```
`isna()` gives True or False for each weight. `.any()` asks whether any are True. This must come first because
`.sum()` skips missing values, so `{"A": 1.0, "B": NaN}` would otherwise pass the sum check.

```python
if (series < 0).any():
    raise ValueError(f"Weights must not be negative: {weights}")
```
`series < 0` compares every weight with 0 at once. This project does not allow short selling.

```python
total = series.sum()
if abs(total - 1) > 1e-6:
    raise ValueError(f"Weights must sum to 1, but they sum to {total}")
return series
```
`abs` removes the sign, so this measures how far the total is from 1. `1e-6` means 0.000001. We allow that small
gap because `0.1 + 0.2` is not exactly `0.3` in a computer, so demanding exactly 1 would reject valid portfolios.

### `returns.py`

#### `simple_returns`
Formula: `R_t = P_t / P_(t-1) - 1`

```python
returns = prices.pct_change(fill_method=None)
```
Calculates each day's percentage change. `fill_method=None` tells pandas never to fill in a missing price with
the previous one. A filled price would look like a real return of exactly 0%.

```python
return returns.iloc[1:]
```
`iloc` selects by position, and `[1:]` means "from the second row onwards". This drops the first row, which is
always `NaN`. Three prices therefore give two returns.

#### `log_returns`
Formula: `r_t = ln(P_t / P_(t-1))`

```python
returns = np.log(prices / prices.shift(1))
```
`shift(1)` moves every price down one row, so each day lines up with the day before:

```
prices:          100    110     99
prices.shift(1): NaN    100    110
```

Dividing gives each day's price ratio, and `np.log` takes the natural logarithm of each one.

```python
return returns.iloc[1:]
```
Drops the empty first row, as before.

Log returns add up neatly over time, which simple returns do not. Simple returns are correct for combining
assets into a portfolio, which is why they are this project's default.

#### `portfolio_returns`
Formula: `R_p = w_1*R_1 + w_2*R_2 + ...`

**Key assumption, ready for an interview:** daily rebalancing. The same weights apply every day, as if you reset
the portfolio each morning at no cost. A real portfolio drifts as its winners grow.

```python
checked_weights = validate_weights(weights)
```
Rejects bad weights and converts them to a Series.

```python
weighted_returns = returns[checked_weights.index] * checked_weights
```
`returns[checked_weights.index]` keeps only the assets we hold, so a benchmark like SPY in the same table is
ignored. Multiplying a DataFrame by a Series matches each *column name* to the Series label, so each column gets
its own weight.

```python
return weighted_returns.sum(axis=1, skipna=False)
```
`axis=1` adds *across* each row, which gives one number per day. (`axis=0` would add down each column.)
`skipna=False` matters. By default, pandas treats a missing value as 0, which would report a wrong return.

#### `cumulative_returns`
Formula: `V_t = (1 + R_1) * (1 + R_2) * ... * (1 + R_t)`

```python
return (1 + returns).cumprod()
```
`1 + returns` turns each return into a growth factor, so 10% becomes 1.10. `.cumprod()` is the running product:

```
returns:      0.10   -0.10
1 + returns:  1.10    0.90
cumprod:      1.10    0.99
```

A 10% gain followed by a 10% loss leaves you at 0.99, not 1.00. That is why we multiply rather than add.

### `risk.py`

#### `volatility`
Formula: `sqrt( sum((R_t - mean)^2) / (n - 1) ) * sqrt(periods)`

```python
vol = returns.std(ddof=1)
```
Sample standard deviation. For a Series this gives one number. For a DataFrame it gives one number per column.

```python
if annualise:
    vol = vol * np.sqrt(periods)
return vol
```
Scales up to a yearly figure if asked. `annualise=False` gives the daily figure.

#### `rolling_volatility`
The same idea, repeated over a sliding window, so you can see risk change over time.

```python
vol = returns.rolling(window).std(ddof=1)
```
For each day, takes the standard deviation of the last `window` returns. The first `window - 1` values are `NaN`,
because a full window is not yet available. The result keeps all its rows, so it still lines up with the dates.

```python
if annualise:
    vol = vol * np.sqrt(periods)
return vol
```
Same as above.

---

## Part 3: What the real data showed

From `notebooks/demo.ipynb`, for 3 Nov 2023 to 2 Nov 2026 (your figures will change slightly as the dates move):

| Asset | Annualised volatility |
|---|---|
| NVDA | 46.66% |
| AAPL | 26.81% |
| MSFT | 26.17% |
| XOM | 23.30% |
| JPM | 23.05% |
| GLD | 21.74% |
| TLT | 12.72% |
| **Portfolio** | **15.58%** |

The weighted average of those seven figures is about 26.9%, yet the portfolio's volatility is only 15.58%. That gap
is **diversification**: the assets do not all fall on the same days, so their moves partly cancel out. Stage 3
explains this properly with correlation.

---

## Part 4: Two things you may run into

**A download fails with "possibly delisted" and `No data downloaded...`.** On this laptop the real cause is Norton
Antivirus, not the ticker. Norton inspects encrypted web traffic by re-signing it with its own certificate. Python
keeps its own list of trusted certificates, which does not include Norton's, so the connection is refused.

Python is right to refuse, so do not turn certificate checking off. Instead, run this in PowerShell from the project
folder. It makes a list that also trusts Norton's certificate, and it applies to that terminal only:

```powershell
Get-Content .venv\Lib\site-packages\certifi\cacert.pem, C:\ProgramData\Norton\Antivirus\wscert.pem | Set-Content .venv\ca_with_norton.pem -Encoding ascii
$env:CURL_CA_BUNDLE = "$PWD\.venv\ca_with_norton.pem"
```

You only need the first line once, or again after rebuilding `.venv`. You need the second line in each new terminal
that downloads data. For a notebook in VS Code, run the second line and then start VS Code from that same terminal
with `code .`. Data that is already cached needs neither.

The demo notebook asks for "the last 3 years", so its dates change daily. **Each new day needs a new download.**

**You see `Pandas4Warning` messages during a download.** These come from inside yfinance, not our code. They warn
about a future pandas change and do not affect the results.

---

## Part 5: Try this

Run these in a Python session, after `.venv\Scripts\activate` and then `python`. None of them use the internet.

**1. Check a calculation by hand.** On paper, work out the returns and growth of 1 unit for prices `[50, 55, 44]`. Then:

```python
import pandas as pd
from riskgauge.returns import simple_returns, cumulative_returns

returns = simple_returns(pd.Series([50.0, 55.0, 44.0]))
print(returns)
print(cumulative_returns(returns))
```

Do your answers match? Why does the final growth figure equal `44 / 50`?

**2. Break the code on purpose.** In `src/riskgauge/risk.py`, inside `volatility`, change `ddof=1` to `ddof=0`. Run
`pytest`. Three tests should fail. Read the first failure message and work out which numbers it is comparing. Then
change it back and confirm that everything passes. A test's value is that it fails when the code goes wrong.

**3. See diversification at its most extreme.** Two assets always move in opposite directions:

```python
import pandas as pd
from riskgauge.returns import portfolio_returns
from riskgauge.risk import volatility

returns = pd.DataFrame({
    "A": [0.01, -0.01, 0.01, -0.01],
    "B": [-0.01, 0.01, -0.01, 0.01],
})
print(volatility(returns))
print(volatility(portfolio_returns(returns, {"A": 0.5, "B": 0.5})))
```

Before running it, predict the portfolio's volatility. Explain the answer in one sentence. Then try weights of
`0.75` and `0.25`, and then `0.5` and `0.6`. What happens each time, and why?
