import pandas as pd
import joblib
import numpy as np

DATA_PATH = "data/processed/quant_training_with_sentiment.csv"
MODEL_PATH = "models/quant_model_with_sentiment.pkl"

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


def backtest():
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])

    # Single stock only (IMPORTANT)
    df = df[df["ticker"] == "AAPL"].copy()
    df = df.sort_values("Date").reset_index(drop=True)

    model = joblib.load(MODEL_PATH)
    df["predicted_return"] = model.predict(df[FEATURES])

    # Directional correctness
    df["correct_direction"] = (
        np.sign(df["predicted_return"]) == np.sign(df[TARGET])
    )

    hit_rate = df["correct_direction"].mean()

    # Precision when predicting UP
    up_signals = df[df["predicted_return"] > 0]
    up_precision = (
        np.sign(up_signals["predicted_return"])
        == np.sign(up_signals[TARGET])
    ).mean()

    print("\n📊 DIRECTIONAL BACKTEST (CORRECT)")
    print("--------------------------------")
    print(f"Hit Rate (overall) : {hit_rate:.2%}")
    print(f"Precision (UP)     : {up_precision:.2%}")
    print(f"Total Samples      : {len(df)}")

    df.to_csv("data/processed/directional_backtest.csv", index=False)
    print("\n✅ Saved: data/processed/directional_backtest.csv")


if __name__ == "__main__":
    backtest()
