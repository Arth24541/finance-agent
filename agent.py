"""Ask a plain-English question about a stock; the agent writes pandas code and runs it.

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    python agent.py AAPL "what was the biggest single-day drop?"

    # or free, no key, offline:
    python agent.py AAPL "what was the biggest single-day drop?" --local qwen2.5-coder:7b
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import anthropic
import yfinance as yf

MODEL = "claude-opus-5"
MAX_TRIES = 3
TIMEOUT_SECONDS = 10

SYSTEM = """You write small pandas scripts that answer questions about stock data.

The data is already saved at data.csv in the working directory. Load it with:
    df = pd.read_csv("data.csv", parse_dates=["Date"], index_col="Date")

Rules:
- Reply with one ```python code block and nothing else. No explanation.
- The script must print the answer as a readable sentence, including the numbers.
- Round money to 2 decimals and percentages to 2 decimals.
- Use only pandas, matplotlib and the standard library. Do not fetch anything
  from the network.
- If the answer is about a series over time (a trend, a drawdown, a comparison
  across periods), also save a chart to chart.png with matplotlib: set a title,
  label both axes, and call plt.savefig("chart.png", dpi=120, bbox_inches="tight").
  For a single scalar answer, do not make a chart.
- If a traceback is shown to you, fix the script and return the whole corrected script."""


def fetch(ticker, period):
    """Price history as a DataFrame, newest last."""
    df = yf.download(ticker, period=period, multi_level_index=False, progress=False)
    if df.empty:
        raise SystemExit(f"No data for {ticker!r} - check the ticker symbol.")
    return df


def profile(df):
    """What the model needs to know about the data before it writes code."""
    lines = [
        f"Rows: {len(df)}",
        f"Date range: {df.index[0].date()} to {df.index[-1].date()}",
        "Columns (name, dtype):",
    ]
    lines += [f"  {name}: {dtype}" for name, dtype in df.dtypes.items()]
    missing = df.isna().sum()
    if missing.any():
        lines.append(f"Missing values: {missing[missing > 0].to_dict()}")
    lines.append("\nFirst 3 rows:\n" + df.head(3).to_string())
    return "\n".join(lines)


def extract_code(text):
    """Pull the python block out of the model's reply."""
    match = re.search(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    return (match.group(1) if match else text).strip()


def run(code, workdir):
    """Execute the script and return (ok, output).

    shortcut: a timeout is the only isolation - generated code runs with your full
    user privileges and can touch any file you can. Upgrade to a Docker container
    with no network and a read-only mount before pointing this at untrusted input.
    """
    script = workdir / "step.py"
    script.write_text(code)
    try:
        done = subprocess.run(
            [sys.executable, script.name],
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return False, f"Script did not finish within {TIMEOUT_SECONDS} seconds."
    if done.returncode != 0:
        return False, done.stderr.strip()
    return True, done.stdout.strip()


def load_env():
    """Read KEY=value lines from .env next to this file. No dependency needed."""
    env_file = Path(__file__).parent / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        # A real environment variable always wins over the file.
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def make_client(local=None):
    """The Claude API by default; a local Ollama model when --local names one."""
    if local:
        from local_model import OllamaClient
        return OllamaClient(local)
    load_env()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit(
            "No API key found.\n\n"
            "Put it in a file called .env next to this script:\n"
            "    ANTHROPIC_API_KEY=sk-ant-...\n\n"
            "Get one at console.anthropic.com. Or run a local model for free "
            "with --local qwen2.5-coder:7b"
        )
    return anthropic.Anthropic()


def save_chart(workdir, chart_dir, ticker, question):
    """Move a chart the script produced out of the temp dir. Returns its path."""
    produced = workdir / "chart.png"
    if not produced.exists():
        return None
    slug = re.sub(r"[^a-z0-9]+", "-", question.lower()).strip("-")[:50]
    dest = Path(chart_dir) / f"{ticker}-{slug}.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(produced.read_bytes())
    return dest


def answer(ticker, question, period="10y", verbose=True, df=None, chart_dir="charts",
           client=None):
    df = fetch(ticker, period) if df is None else df
    client = client or anthropic.Anthropic()

    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        df.to_csv(workdir / "data.csv")

        errors = []
        messages = [{
            "role": "user",
            "content": f"Data for {ticker}:\n{profile(df)}\n\nQuestion: {question}",
        }]

        for attempt in range(1, MAX_TRIES + 1):
            reply = client.messages.create(
                model=MODEL,
                max_tokens=8000,
                system=SYSTEM,
                messages=messages,
            )
            text = "".join(b.text for b in reply.content if b.type == "text")
            code = extract_code(text)

            if verbose:
                print(f"\n--- attempt {attempt}: code ---\n{code}")

            ok, output = run(code, workdir)
            if ok:
                chart = save_chart(workdir, chart_dir, ticker, question)
                return {"answer": output, "attempts": attempt, "chart": chart,
                        "code": code, "errors": errors}

            errors.append(output)
            if verbose:
                print(f"\n--- attempt {attempt} failed ---\n{output}")
            messages += [
                {"role": "assistant", "content": text},
                {"role": "user", "content": f"That script failed:\n\n{output}\n\nFix it."},
            ]

        return {"answer": None, "attempts": MAX_TRIES, "chart": None,
                "code": code, "errors": errors}


def selfcheck():
    """The two pieces that are easy to get wrong: code extraction and the runner."""
    assert extract_code("blah\n```python\nprint(1)\n```\nmore") == "print(1)"
    assert extract_code("```\nprint(2)\n```") == "print(2)"
    assert extract_code("print(3)") == "print(3)"

    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        ok, out = run("print('hi')", workdir)
        assert (ok, out) == (True, "hi"), (ok, out)

        ok, out = run("raise ValueError('boom')", workdir)
        assert not ok and "boom" in out, (ok, out)

        ok, out = run("import time; time.sleep(30)", workdir)
        assert not ok and "did not finish" in out, (ok, out)

    df = yf.download("AAPL", period="6mo", multi_level_index=False, progress=False)
    text = profile(df)
    assert "Close" in text and "Date range" in text, text

    # The whole loop, with a stand-in for the model: first reply is broken, the
    # second is correct. Proves the retry actually rescues and charts come out.
    class FakeClient:
        """Returns a bad script, then a good one."""

        def __init__(self):
            self.messages = self
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            code = (
                "import pandas as pd\ndf = pd.read_csv('data.csv')\nprint(df.Nope.max())"
                if self.calls == 1 else
                "import pandas as pd, matplotlib\n"
                "matplotlib.use('Agg')\n"
                "import matplotlib.pyplot as plt\n"
                "df = pd.read_csv('data.csv', parse_dates=['Date'], index_col='Date')\n"
                "hi = df['Close'].max()\n"
                "print(f'The highest close was {hi:.2f}')\n"
                "df['Close'].plot(title='Close', xlabel='Date', ylabel='USD')\n"
                "plt.savefig('chart.png', dpi=120, bbox_inches='tight')"
            )
            block = type("B", (), {"type": "text", "text": f"```python\n{code}\n```"})()
            return type("R", (), {"content": [block]})()

    fake = FakeClient()
    with tempfile.TemporaryDirectory() as charts:
        result = answer("AAPL", "highest close", df=df, verbose=False,
                        chart_dir=charts, client=fake)
        assert result["attempts"] == 2, result["attempts"]
        assert result["answer"] and "highest close was" in result["answer"], result
        assert f"{df['Close'].max():.2f}" in result["answer"], result["answer"]
        chart = result["chart"]
        assert chart and chart.exists() and chart.stat().st_size > 1000, chart
        assert "savefig" in result["code"], result["code"]
        assert len(result["errors"]) == 1 and "Nope" in result["errors"][0], result["errors"]

    print("selfcheck passed (retry loop and chart verified with a stand-in model)")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--selfcheck":
        selfcheck()
    elif len(args) < 2:
        print(__doc__)
    else:
        local = None
        if "--local" in args:
            i = args.index("--local")
            local = args[i + 1] if len(args) > i + 1 else "qwen2.5-coder:7b"
            del args[i:i + 2]
        result = answer(args[0].upper(), args[1], client=make_client(local))
        plural = "s" if result["attempts"] > 1 else ""
        if result["answer"] is None:
            raise SystemExit(f"\nGave up after {result['attempts']} attempt{plural}.")
        print(f"\n=== answer (took {result['attempts']} attempt{plural}) ===")
        print(result["answer"])
        if result["chart"]:
            print(f"chart: {result['chart']}")
