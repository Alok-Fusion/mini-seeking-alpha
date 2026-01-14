import pandas as pd

FEATURES = [
    "return_7d",
    "return_30d",
    "ma_20",
    "ma_50",
    "volatility_30d",
    "volume_change"
]

TARGET = "future_7d_return"


def prepare_training_data(csv_path):
    # -----------------------------
    # Load data
    # -----------------------------
    df = pd.read_csv(csv_path)

    # -----------------------------
    # Force numeric columns safely
    # -----------------------------
    numeric_cols = ["Open", "High", "Low", "Close", "Volume"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # -----------------------------
    # Date handling & sorting
    # -----------------------------
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["ticker", "Date"]).reset_index(drop=True)

    # -----------------------------
    # Feature engineering
    # -----------------------------

    # Momentum
    df["return_7d"] = df.groupby("ticker")["Close"].pct_change(7, fill_method=None)
    df["return_30d"] = df.groupby("ticker")["Close"].pct_change(30, fill_method=None)

    # Trend
    df["ma_20"] = df.groupby("ticker")["Close"].transform(
        lambda x: x.rolling(20).mean()
    )
    df["ma_50"] = df.groupby("ticker")["Close"].transform(
        lambda x: x.rolling(50).mean()
    )

    # Volatility
    df["daily_return"] = df.groupby("ticker")["Close"].pct_change(fill_method=None)
    df["volatility_30d"] = df.groupby("ticker")["daily_return"].transform(
        lambda x: x.rolling(30).std()
    )

    # Volume
    df["volume_change"] = df.groupby("ticker")["Volume"].pct_change(fill_method=None)

    # -----------------------------
    # Target (future return)
    # -----------------------------
    df["future_7d_return"] = (
        df.groupby("ticker")["Close"]
        .pct_change(7, fill_method=None)
        .shift(-7)
    )

    # -----------------------------
    # Final clean dataset
    # -----------------------------
    df_model = df.dropna(subset=FEATURES + [TARGET])

    df_model.to_csv(
        "C:/Users/ak500/OneDrive/Desktop/IT/mini-seeking-alpha/data/processed/quant_training_data.csv",
        index=False
    )

    print("✅ Training data prepared successfully")
    print("Final shape:", df_model.shape)


if __name__ == "__main__":
    prepare_training_data(
        "C:/Users/ak500/OneDrive/Desktop/IT/mini-seeking-alpha/data/raw/stock_prices.csv"
    )
