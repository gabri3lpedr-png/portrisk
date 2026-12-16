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

## Stage 2: VaR, CVaR, maximum drawdown, Sharpe, Sortino (complete, 6 Nov 2026)

### What was built
- `risk.py`: `historical_var`, `historical_cvar`, `parametric_var`, `parametric_cvar` (normal curve, via scipy),
  `drawdown`, `max_drawdown`.
- `performance.py`: `annualised_return`, `sharpe_ratio`, `downside_deviation`, `sortino_ratio`,
  `benchmark_comparison` (portfolio vs SPY over shared dates).
- `notebooks/demo.ipynb`: Stage 2 section with a per-asset risk table and the portfolio against SPY.
- `docs/learning/stage2.md`: beginner learning note.

### Conventions decided this stage
- VaR, CVaR and maximum drawdown are positive losses (bigger = riskier, like volatility). The day-by-day drawdown
  series is negative. VaR and CVaR are one-day figures at 95% by default.
- Sharpe and Sortino use the simple average return times 252 and an annual risk-free rate (default 0.04).
  `annualised_return` is the compound rate (CAGR), used in the benchmark table.
- Downside deviation divides by all days (n, not n - 1), with the risk-free rate as the target.
- Measures with nothing to measure, or no risk to divide by, return NaN rather than 0 or infinity.

### Test status
- 103 of 103 tests pass, with no network access (Python 3.14.8, pandas 3.1.1, scipy 1.18.1).
- Five deliberate bugs were planted in a scratch copy (drawdown ignoring the starting value, CVaR dropping the cutoff day,
  no rounding of 1 - confidence, Sortino dividing by bad days only, missing days counted as time). The tests caught all five.
- Live check for 6 Nov 2023 to 5 Nov 2026 (752 days), risk-free rate 4%: portfolio Sharpe 1.49 (SPY 1.03), maximum
  drawdown 17.66% (SPY 18.76%), 95% one-day historical VaR 1.41%, CVaR 2.14%. A separate plain-numpy calculation
  gives the same figures exactly.

### Open questions
1. Stage 4 needs one VaR for the Risk Score: historical or parametric? Historical is the current default in the
   benchmark table.
2. The risk-free rate is a fixed 4%. A real 3-month Treasury yield series would be more accurate, at the cost of
   another download.
3. Still open from Stage 1: no GitHub remote yet, so the commits exist only on this laptop.

### Changed on 12 Dec 2026
- The annual risk-free rate becomes a daily rate by compounding, `(1 + rf) ** (1/252) - 1`, instead of `rf / 252`.
  Sharpe ratios move by less than 0.01.
- Sharpe and Sortino return 0, not NaN, when there is no risk to divide by. With no data they still return NaN.
- New `beta` and `tracking_error`. Both, plus correlation, are now rows in the `benchmark_comparison` table.
- `docs/learning/stage2.md` is updated to match. Teaching notes stop here, by the owner's decision.

## Stage 3: correlation, covariance, portfolio variance, validation (complete, 12 Dec 2026)

### What was built
- `matrices.py`: `correlation_matrix`, `covariance_matrix`, `portfolio_variance`, `portfolio_volatility`.
- `notebooks/validation.ipynb`: portrisk against FinanceToolkit 2.4.4 on the default portfolio.
- `notebooks/demo.ipynb`: Stage 3 section.

### Test status
- 118 of 118 tests pass, with no network access.

### Validation result (752 daily returns, 13 Dec 2023 to 11 Dec 2026)
- Volatility, VaR, CVaR, maximum drawdown, Sharpe and Sortino all match FinanceToolkit to at least 6 decimals. Its
  functions were given our daily portfolio returns, so this checks the formulas, not the data.
- SPY maximum drawdown in the COVID crash: 33.72%, from 19 Feb to 23 Mar 2020 (expected: roughly 34%).
- Portfolio volatility from the covariance matrix equals the one from daily returns: 16.43%.
- FinanceToolkit needed no API key. It is installed in `.venv` only and is not a dependency.

## Stage 4: Risk Score and calibration (complete, 12 Dec 2026)

### What was built
- `score.py`: `SCORE_SETTINGS` (all anchors and weights), `scale_to_100`, `sub_scores`, `risk_score`, `risk_level`.
- `scripts/calibrate_score.py`: scores the reference portfolios and writes `docs/calibration.md`.

### Calibration
- The references rank in the required order with the original anchors, so **no anchor was changed**:
  Cash 0.0, 60/40 19.8, SPY 28.6, NVDA 73.7, Bitcoin 81.5. The default portfolio scores 26.7.
- Over these three years NVDA was slightly more volatile than Bitcoin (51.9% against 48.6%). Bitcoin ranks higher
  because of its deeper drawdown (63.6% against 47.5%) and lower Sharpe ratio.

### Decisions
- The VaR in the score is always the historical one at 95%, so scores stay comparable.
- With zero volatility the Sharpe sub-score is set to 0. Otherwise Sharpe = 0 would give cash 8 points of risk.
- The words for a score (low below 20, moderate below 40, high below 60, then very high) are a judgement.

### Test status
- 144 of 144 tests pass, with no network access.

## Stage 5: Streamlit dashboard (complete, 12 Dec 2026)

### What was built
- `app/streamlit_app.py`: sidebar inputs, Risk Score, tiles, charts, benchmark table and Excel download.
- `app/charts.py`: the Plotly charts, kept apart so that neither file gets long. Not in the original plan.
- `.streamlit/config.toml`: light theme. `requirements.txt`: streamlit, plotly, openpyxl, and portrisk itself (`-e .`).

### Test status
- 163 of 163 tests pass, with no network access. The dashboard tests run the whole page on made-up prices.
- Checked by hand on live data in Chrome: all 7 charts render, the Excel file opens, and a wrong ticker shows a message.

### Good to know
- Only days when every asset traded are used. With Bitcoin in the portfolio, weekend moves count on Monday.
- The confidence setting changes the VaR tile, the histogram and the Excel file. The Risk Score always uses 95%.

### Deploy
Nobody but the owner can do this, because it needs his GitHub and Streamlit logins.
1. Create an empty repository on github.com named `portrisk`, without a README.
2. In the project folder, run the following, with your own GitHub username:
   `git remote add origin https://github.com/USERNAME/portrisk.git` and then `git push -u origin main`
3. Go to https://share.streamlit.io, sign in with GitHub, and choose **Create app**.
4. Pick the repository, branch `main`, and main file path `app/streamlit_app.py`.
5. Open **Advanced settings** and set the Python version to **3.14**, the version used here. It is set only in this
   menu, and changing it later means deleting the app and deploying it again. No secrets are needed.
6. Choose **Deploy**. The first build takes a few minutes. Then open the app and check that the charts load.

Yahoo Finance sometimes blocks shared cloud servers. If prices do not load there but do on this laptop, that is the
likely cause. Wait and reload the page.

## Stage 6: README, methodology, interview prep (complete, 12 Dec 2026)

### What was built
- `README.md` with a real dashboard screenshot (`docs/dashboard.png`), and `LICENSE` (MIT).
- `docs/methodology.md`: formulas, conventions, score design, calibration, validation, limitations.
- `docs/interview_prep.md`: 15 likely questions with answers.

## Dashboard redesign (complete, 12 Dec 2026)

### What was built
- `.streamlit/config.toml`: colours and Google fonts (Archivo for headings and figures, Geist for text). Light theme only.
- `app/style.css`: everything the theme settings cannot do. Loaded once, at the top of `main`.
- `app/charts.py`: one Plotly template, "portrisk", shared by every chart. The Risk Score dial now marks the reference
  portfolios from `docs/calibration.md`.
- `app/streamlit_app.py`: four tabs, cards, metric hints, grouped inputs, a reset button and a footer.

### Good to know
- The bars beside the dial used to show sub-scores out of 100. They now show the points each metric adds to the score
  (weight * sub-score), so they add up to the Risk Score. The sub-scores are still in the hover text and the Excel file.
- `REFERENCE_SCORES` and `LEVEL_LIMITS` in `charts.py` are copied from `docs/calibration.md` and `score.risk_level`. If
  either changes, change them too.
- `style.css` relies on names inside Streamlit's pages (`data-testid`). A Streamlit update could rename them, which would
  affect the look but not the numbers.

### Test status
- 163 of 163 tests pass. No test, metric or library code was changed.
- Checked on live data at 1440, 768 and 390 pixels wide.

## Preset portfolios (complete, 12 Dec 2026)

### What was built
- `app/presets.py`: the default portfolio, moved here unchanged, and "Energy transition". A new preset is one new entry.
- Sidebar: a preset selector. Editing the table switches it to "Custom" and keeps the edits. Choosing "Custom" starts
  from an empty table, with a prompt in place of the charts. "Reset to default" goes back.
- Main page: a badge under the header with the active preset. Blue is the default, green is Energy transition.
- `tests/test_presets.py`: 12 tests.

### Results (752 daily returns, 13 Dec 2023 to 11 Dec 2026, risk-free rate 4%)
- Diversified sample 26.7 (moderate risk). Energy transition 49.3 (high risk).
- All eight Energy transition tickers have the full three years of prices.

### Test status
- 175 of 175 tests pass, with no network access.

## Final status
- All six stages are complete. 163 of 163 tests pass, with no network access.
- Risk Scores: Cash 0.0, 60/40 19.8, S&P 500 28.6, NVIDIA 73.7, Bitcoin 81.5. Default portfolio 26.7.
- Left for the owner: push to GitHub and deploy (see **Deploy** in Stage 5), then add the app's link to the README.

### Draft CV bullets
- Built a Python portfolio risk library and Streamlit dashboard covering volatility, VaR, CVaR, drawdown, Sharpe and
  covariance, with 163 automated tests; six key metrics match an independent library to 6 decimal places.
- Designed a 0-100 Risk Score and checked it on five reference portfolios over 3 years of daily data; it ranked them in the
  expected order, from cash (0.0) and a 60/40 fund (19.8) to the S&P 500 (28.6), NVIDIA (73.7) and Bitcoin (81.5).

### Possible next steps
- Test the VaR out of sample: count how often later losses exceed it.
- Use the actual 3-month Treasury yield instead of a fixed 4%.

## Paid API for AI agents (in progress, 16 Dec 2026)

### What was built
- `api/`: a FastAPI web service around the library. `POST /v1/risk` takes daily prices and weights and returns
  portfolio and per-asset risk figures, correlations and the Risk Score. Details in `api/README.md`.
- `api/payments.py`: x402 paywall, $0.05 USDC per call, on the Base Sepolia test network by default.
  All settings come from environment variables.
- The buyer sends the prices, so no market data is resold. Output is analytics only.
- `api/Dockerfile`, `railway.json`, `.dockerignore`: deployment to Railway.
- `tests/test_api.py`: 10 tests, including the 402 price quote, with the facilitator faked so no network is needed.
  They are skipped if the API packages are not installed.

### Test status
- 154 of 154 tests pass (library + API), without the dashboard tests that need Streamlit.

### Open questions
1. Done (16 Dec 2026): live at https://portrisk-production.up.railway.app. One real paid call on Base Sepolia
   settled through the PayAI facilitator (tx 0x28f71bd5...968b1). Test script: `scripts/pay_test.py`.
2. Mainnet: needs a Coinbase Developer Platform API key and a small change to send it to the facilitator.
3. MCP tool built (16 Dec 2026): `src/portrisk_mcp/`, one tool, `portfolio_risk`. It takes tickers and weights,
   downloads prices on the user's computer, pays the API through x402 (capped by PORTRISK_MAX_PRICE) and
   returns the results. Setup in `src/portrisk_mcp/README.md`; 4 tests in `tests/test_mcp.py`.
4. Next: list the API and the MCP server in x402 and MCP directories.
