import pandas as pd
from sentiment_scoring import score_sentiment

def build_daily_sentiment():
    df = pd.read_csv("data/raw/stock_texts_real.csv")
    df["date"] = pd.to_datetime(df["date"])

    df["sentiment_score"] = score_sentiment(df["text"].tolist())

    daily = (
        df.groupby(["ticker", "date"])["sentiment_score"]
        .mean()
        .reset_index()
    )

    daily.to_csv("data/processed/daily_sentiment.csv", index=False)
    print("✅ Real daily sentiment saved:", daily.shape)


if __name__ == "__main__":
    build_daily_sentiment()
