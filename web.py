"""Web front end for the agent. Ask a question about any market in the world.

    python web.py                      # http://localhost:8000
    python web.py --local              # free, uses a local Ollama model
    python web.py --local qwen2.5-coder:14b

Serves one page and three endpoints. The agent itself is unchanged - this is a
thin layer over agent.answer().
"""

import argparse
import base64
import traceback
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

import agent
import tickers

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="finance-agent")

# Set by main(); None means use the Claude API.
LOCAL_MODEL = None
_client = None


def client():
    """One client for the process, built on first use so startup never fails."""
    global _client
    if _client is None:
        _client = agent.make_client(LOCAL_MODEL)
    return _client


class Question(BaseModel):
    question: str
    period: str = "5y"
    symbol: str | None = None     # set to override what the resolver picked


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/config")
def config():
    """What the page needs to know about the backend it's talking to."""
    return {"model": LOCAL_MODEL or agent.MODEL,
            "local": LOCAL_MODEL is not None}


@app.get("/api/search")
def search(q: str):
    """Symbol suggestions, for overriding the resolver."""
    if not q.strip():
        return {"results": []}
    found = tickers.resolve(q.strip())
    return {"results": [found] if found else []}


@app.post("/api/ask")
def ask(body: Question):
    question = body.question.strip()
    if not question:
        return JSONResponse({"error": "Type a question first."}, status_code=400)

    instrument = (tickers.resolve(body.symbol) if body.symbol
                  else tickers.resolve_from_question(question))
    if not instrument:
        return JSONResponse(
            {"error": "Couldn't tell which market this is about. Name a company "
                      "or index — Reliance, Nifty 50, Apple, FTSE."},
            status_code=422)

    try:
        df = agent.fetch(instrument["symbol"], body.period)
    except SystemExit as e:
        return JSONResponse({"error": str(e), "instrument": instrument},
                            status_code=422)

    try:
        result = agent.answer(instrument["symbol"], question, df=df,
                              verbose=False, client=client(),
                              chart_dir=STATIC / "charts")
    except SystemExit as e:                      # Ollama down, or no API key
        return JSONResponse({"error": str(e)}, status_code=503)
    except Exception:
        traceback.print_exc()
        return JSONResponse({"error": "The agent crashed. Check the terminal."},
                            status_code=500)

    chart = None
    if result["chart"]:
        chart = "data:image/png;base64," + base64.b64encode(
            Path(result["chart"]).read_bytes()).decode()

    return {
        "instrument": instrument,
        "answer": result["answer"],
        "code": result["code"],
        "attempts": result["attempts"],
        "errors": result["errors"],
        "chart": chart,
        "rows": len(df),
        "from": str(df.index[0].date()),
        "to": str(df.index[-1].date()),
        "period": body.period,
    }


def main():
    global LOCAL_MODEL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", nargs="?", const="qwen2.5-coder:7b",
                        help="use a local Ollama model instead of the Claude API")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    LOCAL_MODEL = args.local

    import uvicorn
    print(f"\n  finance-agent -> http://localhost:{args.port}")
    print(f"  model: {LOCAL_MODEL or agent.MODEL}\n")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
