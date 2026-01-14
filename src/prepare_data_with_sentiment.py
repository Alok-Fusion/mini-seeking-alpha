import pandas as pd

FEATURES = [
    "return_7d",
    "return_30d",
    "ma_20",
    "ma_50",
    "volatility_30d",
    "volume_change",
    "sentiment_score"
]

TARGET = "future_7d_return"


def prepare_with_sentiment(price_csv, sentiment_csv):
    prices = pd.read_csv(price_csv)
    sentiment = pd.read_csv(sentiment_csv)

    prices["Date"] = pd.to_datetime(prices["Date"])
    sentiment["date"] = pd.to_datetime(sentiment["date"])

    # Merge
    df = prices.merge(
        sentiment,
        left_on=["ticker", "Date"],
        right_on=["ticker", "date"],
        how="left"
    )

    # Neutral when no news
    df["sentiment_score"] = df["sentiment_score"].fillna(0.0)

    df_model = df.dropna(subset=FEATURES + [TARGET])

    df_model.to_csv(
        "C:/Users/ak500/OneDrive/Desktop/IT/mini-seeking-alpha/data/processed/quant_training_with_sentiment.csv",
        index=False
    )

    print("✅ Quant data with sentiment ready:", df_model.shape)


if __name__ == "__main__":
    prepare_with_sentiment(
        "C:/Users/ak500/OneDrive/Desktop/IT/mini-seeking-alpha/data/processed/quant_training_data.csv",
        "C:/Users/ak500/OneDrive/Desktop/IT/mini-seeking-alpha/data/processed/daily_sentiment.csv"
    )
