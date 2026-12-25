import yfinance as yf

prices = yf.download("AAPL", period="1mo", multi_level_index=False)
prices["Return"] = prices["Close"].pct_change()

print(prices.tail())
print("Average daily return:", prices["Return"].mean())
