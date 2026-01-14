---

# Mini Seeking Alpha

### Sentiment-Augmented Quantitative ML System

An end-to-end machine learning project that combines **financial news sentiment** with **quantitative technical indicators** to generate **BUY / HOLD / SELL** stock signals.

This project focuses on **correct ML system design, honest evaluation, and production-style pipelines**.

---

## 🚀 Project Overview

Inspired by *Seeking Alpha–style* research systems, this project integrates **human language (news)** with **market data** to predict short-term stock direction.

Rather than chasing unrealistic profit curves, the emphasis is on:

* Signal quality
* Evaluation correctness
* Robust engineering decisions

---

## 🧠 Key Features

* 📰 Real financial news ingestion (Yahoo Finance)
* 🤖 Transformer-based sentiment analysis using **FinBERT (PyTorch)**
* 📊 Technical indicators:

  * 7-day & 30-day returns
  * 20 & 50 day moving averages
  * 30-day volatility
  * Volume change
* 🌳 Quant ML model (Random Forest)
* 📈 Directional backtesting (signal quality, not fake PnL)
* 🖥️ Interactive **Streamlit dashboard** for live inference

---

## 📊 Evaluation & Results

Because the target label is a **future multi-day return**, naïve PnL compounding would be misleading.
Instead, the model is evaluated using **directional accuracy**, which is standard practice before execution-level backtesting.

**Results:**

* **Directional Hit Rate:** ~78%
* **Precision on UP signals:** ~79%
* **Samples evaluated:** ~1,200

These metrics indicate **predictive signal quality**, not guaranteed profitability.

---

## 🏗️ System Architecture

```
Yahoo Finance News
        ↓
Headline + Summary
        ↓
FinBERT (PyTorch)
        ↓
Daily Sentiment Score
        ↓
Merge with Price Features
        ↓
Quant ML Model
        ↓
BUY / HOLD / SELL Signal
        ↓
Streamlit Dashboard
```

---

## 📂 Project Structure

```
mini-seeking-alpha/
│
├── src/
│   ├── fetch_real_news.py
│   ├── sentiment_scoring.py
│   ├── build_daily_sentiment_real.py
│   ├── prepare_data.py
│   ├── prepare_data_with_sentiment.py
│   ├── train_quant_model.py
│   ├── train_quant_with_sentiment.py
│   └── backtest_strategy.py
│
├── app.py
├── README.md
└── .gitignore
```

> Large artifacts such as datasets, trained models, and caches are intentionally excluded from version control.

---

## ▶️ How to Run

```bash
conda activate finbert
python src/fetch_real_news.py
python src/build_daily_sentiment_real.py
python src/prepare_data_with_sentiment.py
python src/train_quant_with_sentiment.py
streamlit run app.py
```

---

## 🔧 Tech Stack

* **Language:** Python
* **ML / NLP:** PyTorch, Transformers, FinBERT
* **Modeling:** scikit-learn
* **Data:** Pandas, NumPy
* **Visualization:** Streamlit
* **Tooling:** Git, GitHub

---

## 🧠 Engineering Focus

* Avoided data leakage and invalid backtests
* Used **directional accuracy** instead of misleading profit curves
* Debugged real-world ML infra issues (NumPy / TensorFlow / JAX conflicts)
* Script-based, reproducible pipeline (no notebooks)
* Clear separation of ingestion, training, evaluation, and inference

---

## ⚠️ Limitations

* News availability varies by stock and date
* No transaction costs or slippage modeled
* Not intended for live trading
* Educational / research-focused prototype

---

## 📌 Disclaimer

This project is for **educational and research purposes only**.
It does **not** constitute financial or investment advice.

---

## 👤 Author

**Alok Kushwaha**
GitHub: [https://github.com/Alok-Fusion](https://github.com/Alok-Fusion)

---
