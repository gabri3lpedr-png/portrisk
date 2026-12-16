# portrisk API

The portrisk library as a paid web service for AI agents. An agent sends daily prices
and portfolio weights to `POST /v1/risk` and pays a small USDC fee per call through
[x402](https://x402.org). It gets back volatility, VaR, CVaR, maximum drawdown, Sharpe,
Sortino, correlations and the 0-100 Risk Score.

The buyer sends the prices. The API never downloads or resells market data: it sells the
calculation, not the data. Output is analytics only, not investment advice.

## Endpoints

| Route | Cost | What it does |
|---|---|---|
| `GET /` | free | Name, price and network |
| `GET /health` | free | Lets Railway check the server is up |
| `GET /docs` | free | Interactive documentation |
| `POST /v1/risk` | `PRICE_PER_CALL` | The analysis |

A payment is only settled when the analysis succeeds. A bad request (weights that do not
sum to 1, too few prices) gets a 422 error and costs nothing.

## Request

```json
{
  "prices": {"AAPL": [190.1, 191.5, "..."], "TLT": [92.4, 92.1, "..."]},
  "weights": {"AAPL": 0.6, "TLT": 0.4},
  "risk_free_rate": 0.04,
  "confidence": 0.95
}
```

Prices are daily closes, oldest first, the same number for every ticker (30 to 2,520).
Up to 50 tickers.

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `PAY_TO_ADDRESS` | not set | Wallet that receives payments. Not set = API is free. |
| `X402_NETWORK` | `eip155:84532` | Base Sepolia test network. `eip155:8453` is Base mainnet. |
| `PRICE_PER_CALL` | `$0.05` | Price in US dollars, paid in USDC. |
| `FACILITATOR_URL` | `https://facilitator.payai.network` | Free test-network facilitator (PayAI). |

## Run it locally

```bash
pip install -e . -r api/requirements.txt
uvicorn api.main:app --reload
```

Open http://127.0.0.1:8000/docs. With `PAY_TO_ADDRESS` unset, every call is free.

## Deploy

`railway.json` and `api/Dockerfile` tell Railway how to build and start the server.
Set `PAY_TO_ADDRESS` in the Railway service's Variables tab.

## Going live with real money (later)

1. Test the full payment flow on Base Sepolia first.
2. Create a Coinbase Developer Platform account for the mainnet facilitator
   (first 1,000 settlements a month are free, then $0.001 each).
3. Change `X402_NETWORK` to `eip155:8453` and `FACILITATOR_URL` to the CDP facilitator,
   and add its API key. This step needs a small code change to send the key.
