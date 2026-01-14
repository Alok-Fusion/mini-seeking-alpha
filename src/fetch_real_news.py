import yfinance as yf
import pandas as pd
from datetime import datetime

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]

def fetch_news():
    rows = []

    for ticker in TICKERS:
        stock = yf.Ticker(ticker)
        news = stock.news

        for item in news:
            title = item.get("title", "")
            summary = item.get("summary", "")
            published = item.get("providerPublishTime", None)

            if published:
                date = datetime.fromtimestamp(published).date()
                text = f"{title}. {summary}"
                rows.append([date, ticker, text])

    df = pd.DataFrame(rows, columns=["date", "ticker", "text"])
    df.to_csv("data/raw/stock_texts_real.csv", index=False)

    print("✅ Real news saved:", df.shape)


if __name__ == "__main__":
    fetch_news()
