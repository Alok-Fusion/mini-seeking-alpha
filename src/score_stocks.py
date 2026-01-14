import pandas as pd
import joblib
import numpy as np

# -----------------------------
# Config
# -----------------------------
DATA_PATH = "C:/Users/ak500/OneDrive/Desktop/IT/mini-seeking-alpha/data/processed/quant_training_with_sentiment.csv"
MODEL_PATH = "C:/Users/ak500/OneDrive/Desktop/IT/mini-seeking-alpha/models/quant_model_with_sentiment.pkl"

FEATURES = [
    "return_7d",
    "return_30d",
    "ma_20",
    "ma_50",
    "volatility_30d",
    "volume_change",
    "sentiment_score"
]

# -----------------------------
# Quant score logic
# -----------------------------
def quant_score(predicted_return):
    clipped = np.clip(predicted_return, -0.10, 0.10)
    score = (clipped + 0.10) / 0.20 * 100
    return round(score, 2)


def quant_signal(score):
    if score >= 70:
        return "BUY"
    elif score >= 40:
        return "HOLD"
    else:
        return "SELL"


def score_stocks():
    # Load data
    df = pd.read_csv(DATA_PATH)

    # Use latest row per stock
    latest = df.sort_values("Date").groupby("ticker").tail(1)

    X = latest[FEATURES]

    # Load model
    model = joblib.load(MODEL_PATH)

    # Predict
    latest["predicted_return"] = model.predict(X)

    # Score
    latest["quant_score"] = latest["predicted_return"].apply(quant_score)
    latest["signal"] = latest["quant_score"].apply(quant_signal)

    output = latest[["ticker", "quant_score", "signal"]]

    print("\n📈 STOCK SCORES")
    print(output)

    output.to_csv("C:/Users/ak500/OneDrive/Desktop/IT/mini-seeking-alpha/data/processed/latest_stock_scores.csv", index=False)
    print("\n✅ Saved: data/processed/latest_stock_scores.csv")


if __name__ == "__main__":
    score_stocks()
