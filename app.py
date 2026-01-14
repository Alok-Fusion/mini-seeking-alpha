import streamlit as st
import pandas as pd
import joblib
import numpy as np

# -----------------------------
# Config
# -----------------------------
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

# -----------------------------
# Helper functions
# -----------------------------
def quant_score(predicted_return):
    clipped = np.clip(predicted_return, -0.1, 0.1)
    return round((clipped + 0.1) / 0.2 * 100, 2)

def signal_from_score(score):
    if score >= 70:
        return "BUY"
    elif score >= 40:
        return "HOLD"
    else:
        return "SELL"

# -----------------------------
# App UI
# -----------------------------
st.set_page_config(page_title="Mini Seeking Alpha", layout="centered")

st.title("📈 Mini Seeking Alpha")
st.caption("Quant + FinBERT Sentiment Dashboard")

# Load data & model
df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"])

model = joblib.load(MODEL_PATH)

# Sidebar
tickers = sorted(df["ticker"].unique())
selected_ticker = st.sidebar.selectbox("Select Stock", tickers)

# Filter latest data
latest = (
    df[df["ticker"] == selected_ticker]
    .sort_values("Date")
    .tail(1)
)

X = latest[FEATURES]
predicted_return = model.predict(X)[0]

score = quant_score(predicted_return)
signal = signal_from_score(score)

# -----------------------------
# Display cards
# -----------------------------
st.subheader(f"📊 {selected_ticker} — Latest Signal")

col1, col2, col3 = st.columns(3)

col1.metric("Quant Score", score)
col2.metric("Signal", signal)
col3.metric("Sentiment", round(latest["sentiment_score"].values[0], 3))

# Direction confidence
direction = "UP 📈" if predicted_return > 0 else "DOWN 📉"
st.markdown(f"### Expected Direction: **{direction}**")

# Raw numbers (optional)
with st.expander("🔍 Model Details"):
    st.write("Predicted Return (7d):", round(predicted_return * 100, 2), "%")
    st.write(latest[FEATURES])

st.caption("⚠️ Educational demo — not financial advice")
