import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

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

TARGET = "future_7d_return"


def train():
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=400,
        max_depth=9,
        min_samples_leaf=15,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    mse = mean_squared_error(y_test, preds)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, preds)

    print("📊 WITH SENTIMENT")
    print("RMSE:", round(rmse, 6))
    print("R²  :", round(r2, 4))

    joblib.dump(model, MODEL_PATH)
    print("✅ Model saved:", MODEL_PATH)


if __name__ == "__main__":
    train()
