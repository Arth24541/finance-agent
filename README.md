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

## The web app

```bash
python web.py                 # http://localhost:8000
python web.py --local         # free, via a local Ollama model
```

One page, one question box, any market Yahoo carries. Type "What was Nifty 50's
maximum drawdown?" and it resolves the name to `^NSEI`, fetches the data, writes
the pandas, runs it, and shows you the answer **next to the code that produced
it** — including any error it read and corrected on the way.

Global coverage comes from `tickers.py`, which maps plain names to Yahoo symbols
(`Reliance` → `RELIANCE.NS`, `Sensex` → `^BSESN`, `Nifty 50` → `^NSEI`) through
Yahoo's own search, so there is no symbol list to maintain.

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

# or free, offline, no API key at all:
ollama pull qwen2.5-coder:7b
python agent.py AAPL "what was the biggest single-day drop?" --local qwen2.5-coder:7b
python evals.py AAPL --local
python agent.py --selfcheck      # verify extraction, errors, timeout and the retry loop

python evals.py AAPL             # score it on 20 questions
python evals.py AAPL -n 5        # just the first 5
python evals.py --selfcheck      # test the grader, no API calls
```

## Planned

- [x] Send a question plus the data's schema to an LLM and get pandas code back
- [x] Run that code in a subprocess with a timeout
- [x] Retry loop: feed the traceback back to the LLM, max 3 tries
- [x] Charts: the script saves one when the question is about a trend
- [x] Eval: 20 questions with ground truth computed in pandas, scored
- [ ] Real sandbox: Docker, no network, read-only mount
- [ ] Company financials, not just prices (revenue growth, margins)
- [ ] Backtesting metrics: Sharpe ratio, max drawdown, win rate
- [ ] FastAPI + React front end, deployed

## How it's evaluated

`evals.py` asks 20 questions whose answers are computed here, in pandas, from the
same DataFrame the agent sees — then checks whether that number appears in the
agent's answer. There is no LLM judge: the truth is arithmetic.

The questions run from "what was the highest closing price" to "what is the
longest streak of consecutive down days", and the scorecard reports three
numbers that matter: how many it got right, how many were **rescued by the retry
loop**, and how many it got on the first try. That middle number is the one that
justifies the retry loop existing.

Grading handles the ways a model actually writes numbers — a fraction printed as
a percentage, thousands separators, a number buried in a sentence full of dates —
and is sign-sensitive, so reporting a drawdown as positive counts as wrong.

## Running it without an API key

`--local <model>` points the agent at a local [Ollama](https://ollama.com) model
instead of the Claude API. Free, offline, no key. `local_model.py` is a ~60-line
urllib adapter presenting the same surface `agent.answer()` expects, so nothing
else changes.

A small local model is also the more interesting thing to evaluate: it writes
broken pandas more often, so the retry loop has something to rescue, and the
score separates first-try correct from retry-rescued.

Not yet measured against the real model. `--selfcheck` verifies the grader and
the retry loop with a stand-in; the score goes here once it has run for real.
