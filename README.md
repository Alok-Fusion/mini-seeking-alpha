project:
  name: Mini Seeking Alpha
  type: Sentiment-Augmented Quantitative ML System
  status: Completed
  purpose: >
    Build an end-to-end machine learning system that combines
    financial news sentiment with technical indicators to generate
    BUY / HOLD / SELL stock signals.

overview:
  summary: >
    This project integrates real financial news sentiment (FinBERT)
    with quantitative price features to predict short-term stock
    direction. The focus is on correct ML system design, honest
    evaluation, and production-style pipelines.
  inspiration: Seeking Alpha–style research systems

features:
  - Real financial news ingestion (Yahoo Finance)
  - Transformer-based sentiment analysis (FinBERT, PyTorch)
  - Technical indicators (returns, moving averages, volatility, volume)
  - Quant ML model (Random Forest)
  - Directional backtesting (signal quality, not naive PnL)
  - Interactive Streamlit dashboard for live inference

evaluation:
  methodology: Directional accuracy and precision
  rationale: >
    Future multi-day return labels make naive PnL backtesting misleading.
    Directional metrics are used to assess predictive signal quality
    before execution-level modeling.
  results:
    hit_rate: "~78%"
    up_signal_precision: "~79%"
    samples_evaluated: "~1200"

architecture:
  flow:
    - Yahoo Finance News
    - Headline + Summary
    - FinBERT (PyTorch)
    - Daily Sentiment Score
    - Merge with Price Features
    - Quant ML Model
    - BUY / HOLD / SELL Signal
    - Streamlit Dashboard

tech_stack:
  language: Python
  ml_nlp:
    - PyTorch
    - Transformers
    - FinBERT
  modeling:
    - scikit-learn
  data:
    - Pandas
    - NumPy
  visualization:
    - Streamlit
  tooling:
    - Git
    - GitHub

project_structure:
  src:
    - fetch_real_news.py
    - sentiment_scoring.py
    - build_daily_sentiment_real.py
    - prepare_data.py
    - prepare_data_with_sentiment.py
    - train_quant_model.py
    - train_quant_with_sentiment.py
    - backtest_strategy.py
  root:
    - app.py
    - README.yaml
    - .gitignore

how_to_run:
  steps:
    - conda activate finbert
    - python src/fetch_real_news.py
    - python src/build_daily_sentiment_real.py
    - python src/prepare_data_with_sentiment.py
    - python src/train_quant_with_sentiment.py
    - streamlit run app.py

engineering_focus:
  highlights:
    - Avoided data leakage and invalid backtests
    - Handled real-world ML environment conflicts (NumPy / TF / JAX)
    - Script-based, reproducible pipeline (no notebooks)
    - Separation of training, inference, and evaluation

limitations:
  - News availability varies by stock and date
  - No transaction costs or slippage modeled
  - Not intended for live trading
  - Educational and research-focused prototype

disclaimer:
  text: >
    This project is for educational and research purposes only and
    does not constitute financial or investment advice.

author:
  name: Alok Kushwaha
  github: https://github.com/Alok-Fusion
