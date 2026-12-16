# portrisk MCP server

Lets Claude Desktop, Claude Code, Cursor and other MCP apps use the paid portrisk API as a
tool. Ask "what's the risk of 50% AAPL, 30% MSFT, 20% TLT?" and the agent calls
`portfolio_risk`. The server downloads the prices on your own computer, pays the API in
USDC through x402, and returns volatility, VaR, CVaR, drawdown, Sharpe, Sortino,
correlations and a 0-100 Risk Score. Analytics only, not investment advice.

## What you need

- [uv](https://docs.astral.sh/uv/), which runs the server without a manual install.
- A wallet holding a few dollars of USDC on Base (test USDC on Base Sepolia while the
  API runs on the test network). Use a separate wallet just for this: its private key goes
  in the config below.

## Claude Desktop

Settings → Developer → Edit Config, then add:

```json
{
  "mcpServers": {
    "portrisk": {
      "command": "uvx",
      "args": ["--from", "portrisk[mcp] @ git+https://github.com/gabri3lpedr-png/portrisk", "portrisk-mcp"],
      "env": {
        "PORTRISK_WALLET_KEY": "0x...your wallet's private key...",
        "PORTRISK_MAX_PRICE": "0.10"
      }
    }
  }
}
```

Restart Claude Desktop. The `portfolio_risk` tool then appears in the tools menu.

## Claude Code

```bash
claude mcp add portrisk -e PORTRISK_WALLET_KEY=0x... -- uvx --from "portrisk[mcp] @ git+https://github.com/gabri3lpedr-png/portrisk" portrisk-mcp
```

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `PORTRISK_WALLET_KEY` | required | Private key of the wallet that pays. |
| `PORTRISK_MAX_PRICE` | `0.10` | Most it will ever pay for one call, in USD. |
| `PORTRISK_API_URL` | the live API | Where the API runs. |

## Cost

$0.05 per call, paid in USDC. Nothing else: no account or subscription.
