# finance-agent

An agent that answers plain-English questions about market data. You ask something
like "what was Apple's average daily return last month?"; the agent writes pandas
code, runs it in a sandbox, reads any error and retries, then answers with numbers
and a chart.

## Status

`agent.py` is the agent: it profiles the data, asks Claude for pandas code, runs it
in a subprocess with a 10-second timeout, and feeds any traceback back for up to 3
tries. `compare.py` prints a full side-by-side breakdown of two stocks — returns,
risk, valuation, fundamentals and ownership. `prices.py` pulls daily prices and computes
daily returns. Both are the deterministic data layer the agent will sit on top of.

## Running it

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python compare.py AAPL GOOGL      # side-by-side breakdown
python compare.py MSFT NVDA 5    # any two tickers, any number of years
python compare.py --selfcheck    # verify the metric math

export ANTHROPIC_API_KEY=sk-ant-...
python agent.py AAPL "what was the biggest single-day drop?"
python agent.py --selfcheck      # verify extraction, errors and the timeout
```

## Planned

- [x] Send a question plus the data's schema to an LLM and get pandas code back
- [x] Run that code in a subprocess with a timeout
- [x] Retry loop: feed the traceback back to the LLM, max 3 tries
- [ ] Real sandbox: Docker, no network, read-only mount
- [ ] Company financials, not just prices (revenue growth, margins)
- [ ] Backtesting metrics: Sharpe ratio, max drawdown, win rate
- [ ] FastAPI + React front end, deployed
