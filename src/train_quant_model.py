import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------
# Config
# -----------------------------
DATA_PATH = "C:/Users/ak500/OneDrive/Desktop/IT/mini-seeking-alpha/data/processed/quant_training_data.csv"
MODEL_PATH = "C:/Users/ak500/OneDrive/Desktop/IT/mini-seeking-alpha/models/quant_model.pkl"

FEATURES = [
    "return_7d",
    "return_30d",
    "ma_20",
    "ma_50",
    "volatility_30d",
    "volume_change"
]

TARGET = "future_7d_return"


def train_model():
    # -----------------------------
    # Load data
    # -----------------------------
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]
    y = df[TARGET]

    # -----------------------------
    # Train / Test split (time-safe)
    # -----------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    # -----------------------------
    # Model
    # -----------------------------
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=20,
        random_state=42,
        n_jobs=-1
    )

    # -----------------------------
    # Train
    # -----------------------------
    model.fit(X_train, y_train)

    # -----------------------------
    # Evaluate
    # -----------------------------
    preds = model.predict(X_test)

    mse = mean_squared_error(y_test, preds)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, preds)

    print("📊 Model Performance")
    print("RMSE:", round(rmse, 6))
    print("R²  :", round(r2, 4))

    # -----------------------------
    # Save model
    # -----------------------------
    joblib.dump(model, MODEL_PATH)
    print(f"✅ Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
