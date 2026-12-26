"""Score the agent on 20 questions whose answers are computed here, in pandas.

    python evals.py AAPL            # run all 20 (costs real API calls)
    python evals.py AAPL -n 5       # first 5 only
    python evals.py --selfcheck     # test the grader, no API calls

Grading is deterministic: the truth for each question is computed from the same
DataFrame the agent sees, then we check whether that number appears in the
agent's answer. No LLM judge, nothing to argue with.
"""

import argparse
import json
import math
import re
import sys
from datetime import datetime

import yfinance as yf

import agent

TRADING_DAYS = 252


def longest_down_streak(df):
    best = run = 0
    for change in df["Close"].pct_change().dropna():
        run = run + 1 if change < 0 else 0
        best = max(best, run)
    return best


# kind decides how the answer is matched:
#   pct   - truth is a fraction; the agent may print it as 0.0271 or 2.71%
#   count - a whole number, must match exactly
#   value - money or a ratio, matched within tolerance
QUESTIONS = [
    ("What was the average daily return?",
     lambda d: d["Close"].pct_change().mean(), "pct"),
    ("What was the total return over the whole period?",
     lambda d: d["Close"].iloc[-1] / d["Close"].iloc[0] - 1, "pct"),
    ("What was the highest closing price?",
     lambda d: d["Close"].max(), "value"),
    ("What was the lowest closing price?",
     lambda d: d["Close"].min(), "value"),
    ("What was the annualized volatility?",
     lambda d: d["Close"].pct_change().std() * math.sqrt(TRADING_DAYS), "pct"),
    ("What was the biggest single-day percentage drop?",
     lambda d: d["Close"].pct_change().min(), "pct"),
    ("What was the biggest single-day percentage gain?",
     lambda d: d["Close"].pct_change().max(), "pct"),
    ("What was the maximum drawdown from a running peak?",
     lambda d: (d["Close"] / d["Close"].cummax() - 1).min(), "pct"),
    ("How many trading days are in this data?",
     lambda d: len(d), "count"),
    ("How many days closed higher than the previous day?",
     lambda d: int((d["Close"].pct_change() > 0).sum()), "count"),
    ("What was the average daily volume?",
     lambda d: d["Volume"].mean(), "value"),
    ("What was the highest single-day volume?",
     lambda d: d["Volume"].max(), "value"),
    ("What is the latest 50-day moving average of the close?",
     lambda d: d["Close"].rolling(50).mean().iloc[-1], "value"),
    ("What was the best calendar year return?",
     lambda d: d["Close"].resample("YE").last().pct_change().max(), "pct"),
    ("What was the worst calendar month return?",
     lambda d: d["Close"].resample("ME").last().pct_change().min(), "pct"),
    ("What is the longest streak of consecutive down days?",
     longest_down_streak, "count"),
    ("What percentage of days closed higher than they opened?",
     lambda d: (d["Close"] > d["Open"]).mean(), "pct"),
    ("What was the average intraday range as a percentage of the close?",
     lambda d: ((d["High"] - d["Low"]) / d["Close"]).mean(), "pct"),
    ("What is the Sharpe ratio assuming a zero risk-free rate?",
     lambda d: d["Close"].pct_change().mean() / d["Close"].pct_change().std()
     * math.sqrt(TRADING_DAYS), "value"),
    ("What was the correlation between daily volume and absolute daily return?",
     lambda d: d["Volume"].corr(d["Close"].pct_change().abs()), "value"),
]

NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def numbers_in(text):
    """Every number in the text, commas stripped."""
    out = []
    for match in NUMBER.findall(text):
        try:
            out.append(float(match.replace(",", "")))
        except ValueError:
            pass
    return out


def grade(output, expected, kind, tolerance=0.01):
    """Does the agent's answer contain the expected number?"""
    if output is None:
        return False
    found = numbers_in(output)
    if not found:
        return False

    if kind == "count":
        return any(abs(n - expected) < 0.5 for n in found)

    # A percentage may be printed as the fraction or as the percent.
    targets = [expected, expected * 100] if kind == "pct" else [expected]
    for target in targets:
        for n in found:
            if target == 0:
                if abs(n) < 1e-9:
                    return True
            elif abs(n - target) <= abs(target) * tolerance:
                return True
    return False


def run(ticker, period="5y", limit=None, verbose=False, client=None):
    df = agent.fetch(ticker, period)
    client = client or agent.make_client()
    questions = QUESTIONS[:limit] if limit else QUESTIONS
    results = []

    for i, (question, truth, kind) in enumerate(questions, 1):
        expected = truth(df)
        try:
            result = agent.answer(
                ticker, question, df=df, verbose=verbose, client=client)
            output, attempts, chart = (result["answer"], result["attempts"],
                                       result["chart"])
        except Exception as e:                      # an API or SDK failure, not a wrong answer
            output, attempts, chart = None, 0, None
            print(f"{i:2}. ERROR {type(e).__name__}: {e}", file=sys.stderr)

        passed = grade(output, expected, kind)
        results.append({
            "question": question, "kind": kind, "expected": float(expected),
            "passed": passed, "attempts": attempts,
            "rescued_by_retry": passed and attempts > 1,
            "chart": str(chart) if chart else None,
            "output": output,
        })
        mark = "PASS" if passed else "FAIL"
        retry = f" (attempt {attempts})" if attempts > 1 else ""
        print(f"{i:2}. {mark}{retry}  {question}")
        if not passed and output:
            print(f"      expected ~{expected:.6g}, got: {output.splitlines()[0][:90]}")

    return results


def scorecard(results, ticker):
    passed = sum(r["passed"] for r in results)
    rescued = sum(r["rescued_by_retry"] for r in results)
    charts = sum(r["chart"] is not None for r in results)
    total = len(results)
    lines = [
        "",
        "=" * 60,
        f"{ticker}: {passed}/{total} correct ({passed / total:.0%})",
        f"rescued by the retry loop: {rescued}",
        f"first-try correct: {passed - rescued}",
        f"charts produced: {charts}",
        "=" * 60,
    ]
    if failures := [r["question"] for r in results if not r["passed"]]:
        lines.append("Failed:")
        lines += [f"  - {q}" for q in failures]
    return "\n".join(lines)


def selfcheck():
    """The grader, against answers written the way a model actually writes them."""
    assert numbers_in("The drop was -8.52% on 2020-03-16") == [-8.52, 2020.0, -3.0, -16.0]
    assert numbers_in("Average volume: 1,234,567.8") == [1234567.8]
    assert numbers_in("no digits here") == []

    # a fraction reported as a percentage, and the reverse
    assert grade("The biggest drop was -12.86%", -0.1286, "pct")
    assert grade("The biggest drop was -0.1286", -0.1286, "pct")
    assert not grade("The biggest drop was -11.0%", -0.1286, "pct")

    # tolerance
    assert grade("High was $255.01", 255.0, "value")
    assert not grade("High was $280.00", 255.0, "value")

    # counts are exact
    assert grade("There were 1258 trading days", 1258, "count")
    assert not grade("There were 1257 trading days", 1258, "count")

    # a number anywhere in a sentence full of other numbers still counts
    assert grade("Between 2020 and 2025 the max drawdown was 31.43% over 1258 days",
                 -0.3143, "pct") is False, "sign must matter"
    assert grade("Between 2020 and 2025 the max drawdown was -31.43%",
                 -0.3143, "pct")

    # zero and failure cases
    assert grade("The answer is 0.0", 0.0, "value")
    assert not grade(None, 1.0, "value")
    assert not grade("the script printed nothing useful", 1.0, "value")

    df = yf.download("AAPL", period="1y", multi_level_index=False, progress=False)
    for question, truth, kind in QUESTIONS:
        value = truth(df)
        assert value is not None and not (isinstance(value, float) and math.isnan(value)), \
            f"truth for {question!r} came back as {value!r}"
    assert longest_down_streak(df) >= 1

    print(f"selfcheck passed ({len(QUESTIONS)} questions, truth computed for each)")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ticker", nargs="?", default="AAPL")
    parser.add_argument("-n", "--limit", type=int, help="run only the first N questions")
    parser.add_argument("-p", "--period", default="5y")
    parser.add_argument("-v", "--verbose", action="store_true", help="print generated code")
    parser.add_argument("--local", nargs="?", const="qwen2.5-coder:7b",
                        help="score a local Ollama model instead - free, no API key")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()

    if args.selfcheck:
        selfcheck()
        return

    ticker = args.ticker.upper()
    client = agent.make_client(args.local)
    results = run(ticker, args.period, args.limit, args.verbose, client)
    print(scorecard(results, ticker))

    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    path = f"eval-{ticker}-{stamp}.json"
    with open(path, "w") as f:
        json.dump({"ticker": ticker, "period": args.period,
                   "model": args.local or agent.MODEL, "results": results}, f, indent=2)
    print(f"\nFull results: {path}")


if __name__ == "__main__":
    main()
