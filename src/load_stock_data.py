import yfinance as yf
import pandas as pd

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]

all_data = []

for ticker in TICKERS:
    df = yf.download(ticker, start="2019-01-01", end="2024-01-01")
    df["ticker"] = ticker
    all_data.append(df)

data = pd.concat(all_data)
data = data.reset_index()

data.to_csv("C:/Users/ak500/OneDrive/Desktop/IT/mini-seeking-alpha/data/raw/stock_prices.csv", index=False)
print("Saved:", data.shape)
