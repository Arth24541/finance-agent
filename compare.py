"""Side-by-side comparison of two stocks: returns, risk, valuation, fundamentals, ownership.

Usage: python compare.py AAPL GOOGL [years]
"""

import sys
import math

import pandas as pd
import yfinance as yf

TRADING_DAYS = 252


def metrics(close):
    """Return/risk stats from a daily close price Series."""
    daily = close.pct_change().dropna()
    years = (close.index[-1] - close.index[0]).days / 365.25
    yearly = close.resample("YE").last().pct_change().dropna()

    return {
        "Total return": close.iloc[-1] / close.iloc[0] - 1,
        "CAGR": (close.iloc[-1] / close.iloc[0]) ** (1 / years) - 1,
        "Volatility (annual)": daily.std() * math.sqrt(TRADING_DAYS),
        # Sharpe with a 0% risk-free rate -- fine for ranking two stocks against
        # each other, not a real Sharpe. Phase 2 swaps in the T-bill rate.
        "Sharpe (rf=0)": daily.mean() / daily.std() * math.sqrt(TRADING_DAYS),
        "Max drawdown": (close / close.cummax() - 1).min(),
        "Best year": yearly.max(),
        "Worst year": yearly.min(),
    }


def latest(stmt, row):
    """One row of a financial statement, newest period first, or None."""
    if stmt is None or stmt.empty or row not in stmt.index:
        return None
    return stmt.loc[row].dropna()


def fundamentals(ticker):
    income = ticker.income_stmt
    revenue = latest(income, "Total Revenue")
    profit = latest(income, "Net Income")
    out = {}

    if revenue is not None and len(revenue) > 1:
        yrs = (revenue.index[0] - revenue.index[-1]).days / 365.25
        out["Revenue (latest FY)"] = revenue.iloc[0]
        out["Revenue CAGR (on file)"] = (revenue.iloc[0] / revenue.iloc[-1]) ** (1 / yrs) - 1
        out["Years of statements"] = len(revenue)
    if profit is not None:
        out["Net income (latest FY)"] = profit.iloc[0]
        if revenue is not None:
            out["Net margin"] = profit.iloc[0] / revenue.iloc[0]
    return out


def ownership(ticker):
    out = {}
    holders = ticker.major_holders
    if holders is not None and not holders.empty:
        col = holders.columns[0]
        for key, label in [
            ("insidersPercentHeld", "Held by insiders"),
            ("institutionsPercentHeld", "Held by institutions"),
            ("institutionsCount", "Institutions holding"),
        ]:
            if key in holders.index:
                out[label] = holders.loc[key, col]
    return out


def top_holders(ticker, n=5):
    inst = ticker.institutional_holders
    if inst is None or inst.empty:
        return []
    return list(zip(inst["Holder"].head(n), inst["pctHeld"].head(n)))


def fmt(value, kind):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "n/a"
    if kind == "pct":
        return f"{value * 100:.1f}%"
    if kind == "num":
        return f"{value:.2f}"
    if kind == "money":
        for cut, suffix in [(1e12, "T"), (1e9, "B"), (1e6, "M")]:
            if abs(value) >= cut:
                return f"${value / cut:.2f}{suffix}"
        return f"${value:,.0f}"
    return f"{value:,.0f}"


KIND = {
    "Total return": "pct", "CAGR": "pct", "Volatility (annual)": "pct",
    "Sharpe (rf=0)": "num", "Max drawdown": "pct", "Best year": "pct",
    "Worst year": "pct", "Revenue (latest FY)": "money",
    "Revenue CAGR (on file)": "pct", "Net income (latest FY)": "money",
    "Net margin": "pct", "Years of statements": "int",
    "Held by insiders": "pct", "Held by institutions": "pct",
    "Institutions holding": "int", "Market cap": "money", "Trailing P/E": "num",
    "Forward P/E": "num", "Price / sales": "num", "Dividend yield": "pct",
    "Beta": "num",
}


def section(title, a, b, sym_a, sym_b):
    print(f"\n{title}")
    print("-" * 64)
    for key in dict.fromkeys(list(a) + list(b)):
        kind = KIND.get(key, "num")
        print(f"{key:<26}{fmt(a.get(key), kind):>18}{fmt(b.get(key), kind):>18}")


def valuation(info):
    yld = info.get("dividendYield")
    return {
        "Market cap": info.get("marketCap"),
        "Trailing P/E": info.get("trailingPE"),
        "Forward P/E": info.get("forwardPE"),
        "Price / sales": info.get("priceToSalesTrailing12Months"),
        # Yahoo returns this as a percent (2.5 == 2.5%), unlike every other ratio.
        "Dividend yield": yld / 100 if yld else None,
        "Beta": info.get("beta"),
    }


def compare(sym_a, sym_b, years=10):
    a, b = yf.Ticker(sym_a), yf.Ticker(sym_b)
    close_a = a.history(period=f"{years}y")["Close"]
    close_b = b.history(period=f"{years}y")["Close"]
    info_a, info_b = a.info, b.info

    print("=" * 64)
    print(f"{sym_a} vs {sym_b}   ({years}-year price history)")
    print("=" * 64)
    print(f"{'':<26}{sym_a:>18}{sym_b:>18}")
    print(f"{'Company':<26}{info_a.get('shortName', 'n/a')[:17]:>18}{info_b.get('shortName', 'n/a')[:17]:>18}")
    print(f"{'Sector':<26}{str(info_a.get('sector'))[:17]:>18}{str(info_b.get('sector'))[:17]:>18}")
    print(f"{'Price history from':<26}{close_a.index[0].date().isoformat():>18}{close_b.index[0].date().isoformat():>18}")

    section("RETURNS AND RISK", metrics(close_a), metrics(close_b), sym_a, sym_b)
    section("VALUATION (today)", valuation(info_a), valuation(info_b), sym_a, sym_b)
    section("FUNDAMENTALS", fundamentals(a), fundamentals(b), sym_a, sym_b)
    section("OWNERSHIP", ownership(a), ownership(b), sym_a, sym_b)

    for sym, tk in [(sym_a, a), (sym_b, b)]:
        holders = top_holders(tk)
        if holders:
            print(f"\nTop institutional holders - {sym}")
            print("-" * 64)
            for name, pct in holders:
                print(f"  {str(name)[:42]:<44}{fmt(pct, 'pct'):>18}")

    print("\nSource: Yahoo Finance via yfinance. Statements cover only the years "
          "Yahoo carries\n(usually 4), not the full price window -- use SEC EDGAR for 10 years of filings.")


def selfcheck():
    """Metric math on series with known answers."""
    idx = pd.date_range("2020-01-01", "2022-01-01", freq="D")
    doubled = pd.Series([100 * (2 ** (i / (len(idx) - 1) / 1)) for i in range(len(idx))], index=idx)
    m = metrics(doubled)
    assert abs(m["Total return"] - 1.0) < 1e-6, m["Total return"]
    assert abs(m["CAGR"] - (2 ** 0.5 - 1)) < 0.01, m["CAGR"]
    assert m["Max drawdown"] == 0, m["Max drawdown"]

    dip = pd.Series([100, 50, 100], index=pd.date_range("2021-01-01", periods=3, freq="D"))
    assert abs(metrics(dip)["Max drawdown"] + 0.5) < 1e-9

    assert fmt(None, "pct") == "n/a"
    assert fmt(1.23e12, "money") == "$1.23T"
    assert fmt(0.0512, "pct") == "5.1%"
    print("selfcheck passed")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--selfcheck":
        selfcheck()
    else:
        sym_a = args[0].upper() if args else "AAPL"
        sym_b = args[1].upper() if len(args) > 1 else "GOOGL"
        compare(sym_a, sym_b, int(args[2]) if len(args) > 2 else 10)
