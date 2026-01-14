import pandas as pd
from sentiment_scoring import score_sentiment

TEXT_DATA_PATH = "C:/Users/ak500/OneDrive/Desktop/IT/mini-seeking-alpha/data/raw/stock_texts.csv"
OUT_PATH = "C:/Users/ak500/OneDrive/Desktop/IT/mini-seeking-alpha/data/processed/daily_sentiment.csv"


def build_daily_sentiment():
    df = pd.read_csv(TEXT_DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])

    # Score each text
    df["sentiment_score"] = score_sentiment(df["text"].tolist())

    # Aggregate per stock per day
    daily = (
        df.groupby(["ticker", "date"])["sentiment_score"]
        .mean()
        .reset_index()
    )

    daily.to_csv(OUT_PATH, index=False)
    print("✅ Daily sentiment saved:", daily.shape)


if __name__ == "__main__":
    build_daily_sentiment()
