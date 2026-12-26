"""Turn a plain-English question into a Yahoo Finance symbol, anywhere in the world.

    resolve_from_question("how volatile was Reliance last year?")
    -> {"symbol": "RELIANCE.NS", "name": "RELIANCE INDUSTRIES LTD", ...}

Yahoo covers ~70 exchanges through symbol suffixes (.NS for NSE, .BO for BSE,
.L for London, .T for Tokyo). yf.Search does the lookup, so there is no symbol
list to maintain. ALIASES only exists for the shorthand people actually type,
where a search would otherwise return an ETF tracking the thing instead of the
thing itself.
"""

import re

import yfinance as yf

ALIASES = {
    # India
    "nifty": "^NSEI", "nifty 50": "^NSEI", "nifty50": "^NSEI",
    "sensex": "^BSESN", "bse sensex": "^BSESN", "bse": "^BSESN",
    "bank nifty": "^NSEBANK", "banknifty": "^NSEBANK",
    "nse": "^NSEI", "indian market": "^NSEI", "india": "^NSEI",
    # United States
    "s&p": "^GSPC", "s&p 500": "^GSPC", "sp500": "^GSPC", "spx": "^GSPC",
    "dow": "^DJI", "dow jones": "^DJI", "nasdaq": "^IXIC",
    "russell 2000": "^RUT", "vix": "^VIX", "us market": "^GSPC",
    # Elsewhere
    "ftse": "^FTSE", "ftse 100": "^FTSE", "nikkei": "^N225",
    "hang seng": "^HSI", "dax": "^GDAXI", "cac": "^FCHI",
    "shanghai": "000001.SS", "asx": "^AXJO", "tsx": "^GSPTSE",
    # Commodities and crypto
    "gold": "GC=F", "silver": "SI=F", "crude": "CL=F", "oil": "CL=F",
    "brent": "BZ=F", "bitcoin": "BTC-USD", "btc": "BTC-USD",
    "ethereum": "ETH-USD", "eth": "ETH-USD",
}

# Words that start questions or describe metrics - never an instrument name.
NOISE = {
    "what", "what's", "whats", "how", "how's", "when", "which", "who", "why",
    "was", "is", "are", "were", "did", "does", "do", "the", "a", "an", "of",
    "in", "on", "at", "for", "to", "from", "over", "and", "or", "vs", "versus",
    "last", "this", "past", "year", "years", "month", "months", "week", "weeks",
    "day", "days", "decade", "ytd", "average", "mean", "median", "total",
    "biggest", "largest", "smallest", "highest", "lowest", "best", "worst",
    "single", "daily", "weekly", "monthly", "annual", "annualized",
    "return", "returns", "price", "prices", "close", "closing", "open",
    "volume", "volatility", "drawdown", "sharpe", "ratio", "streak", "drop",
    "gain", "loss", "profit", "percent", "percentage", "much", "many",
    "stock", "share", "shares", "index", "market", "markets", "me", "my",
    "show", "give", "tell", "compare", "between", "its", "it", "has", "have",
}


def candidates(question):
    """Phrases from the question that might name an instrument, best guess first."""
    out = []

    # Explicit quotes and $TICKER win outright.
    out += re.findall(r'"([^"]+)"', question)
    out += re.findall(r"\$([A-Za-z.\-^=]{1,12})", question)

    # A run of capitalised words mid-sentence usually is a name.
    for match in re.findall(r"\b([A-Z][\w&.]*(?:\s+[A-Z][\w&.]*)*)\b", question):
        if match.lower() not in NOISE and len(match) > 1:
            out.append(match)

    # Fall back to any word that is not question scaffolding.
    words = re.findall(r"[A-Za-z][\w&.\-]*", question)
    out += [w for w in words if w.lower() not in NOISE and len(w) > 1]

    seen = set()
    return [c for c in out if not (c.lower() in seen or seen.add(c.lower()))]


def search(term):
    """First equity, index, ETF or currency Yahoo returns for a term."""
    try:
        quotes = yf.Search(term, max_results=6).quotes or []
    except Exception:
        return None
    wanted = ("EQUITY", "INDEX", "ETF", "CRYPTOCURRENCY", "CURRENCY", "FUTURE")
    for quote in quotes:
        if quote.get("quoteType") in wanted and quote.get("symbol"):
            return {
                "symbol": quote["symbol"],
                "name": quote.get("shortname") or quote.get("longname") or quote["symbol"],
                "exchange": quote.get("exchDisp") or "",
                "kind": quote.get("quoteType", "").title(),
            }
    return None


def resolve(term):
    """One term to a symbol. Aliases first, then Yahoo's search."""
    key = term.lower().strip()
    if key in ALIASES:
        symbol = ALIASES[key]
        found = search(symbol) or {}
        return {"symbol": symbol, "name": found.get("name", symbol),
                "exchange": found.get("exchange", ""),
                "kind": found.get("kind", "Index"), "matched_on": term}
    found = search(term)
    return {**found, "matched_on": term} if found else None


def resolve_from_question(question):
    """The instrument a question is about, or None if nothing looks like one."""
    text = question.lower()
    # Longest alias first, so "bank nifty" beats "nifty".
    for alias in sorted(ALIASES, key=len, reverse=True):
        if re.search(rf"\b{re.escape(alias)}\b", text):
            return resolve(alias)
    for term in candidates(question)[:4]:
        if found := resolve(term):
            return found
    return None


def selfcheck():
    """Alias matching and phrase extraction offline, then a few live lookups."""
    assert "Reliance" in candidates("How volatile was Reliance last year?")
    assert "AAPL" in candidates("what is $AAPL doing")
    assert "Tata Motors" in candidates("Show me Tata Motors returns")
    assert "my name" in candidates('compare "my name" to this')
    # question scaffolding never becomes a candidate
    assert not {c.lower() for c in candidates("What was the average daily return?")} - NOISE

    text = "what is the bank nifty volatility"
    hits = [a for a in sorted(ALIASES, key=len, reverse=True)
            if re.search(rf"\b{re.escape(a)}\b", text)]
    assert hits[0] == "bank nifty", hits

    # Nothing instrument-like at all resolves to nothing.
    assert resolve_from_question("zzqqxx vvbbnn") is None
    # A fuzzy match is not a bug: "weather" really does hit Weatherford. The UI
    # shows what it resolved to so a wrong guess is visible, not silent.
    loose = resolve_from_question("how has the weather been")
    assert loose and loose["matched_on"] == "weather", loose

    live = {
        "what was nifty 50's max drawdown": "^NSEI",
        "sensex return over 5 years": "^BSESN",
        "how volatile is Reliance": "RELIANCE.NS",
        "biggest drop in bitcoin": "BTC-USD",
        "Apple average daily return": "AAPL",
    }
    for question, expected in live.items():
        got = resolve_from_question(question)
        assert got and got["symbol"] == expected, (question, got)
        print(f"  {question!r} -> {got['symbol']} ({got['name']})")

    print("selfcheck passed")


if __name__ == "__main__":
    selfcheck()
