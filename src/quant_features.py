import pandas as pd

def create_features(df):
    df = df.sort_values(["ticker", "Date"])

    df["return_7d"] = df.groupby("ticker")["Close"].pct_change(7)
    df["return_30d"] = df.groupby("ticker")["Close"].pct_change(30)

    df["ma_20"] = df.groupby("ticker")["Close"].transform(lambda x: x.rolling(20).mean())
    df["ma_50"] = df.groupby("ticker")["Close"].transform(lambda x: x.rolling(50).mean())

    df["volatility_30d"] = df.groupby("ticker")["Close"].transform(
        lambda x: x.pct_change().rolling(30).std()
    )

    df["volume_change"] = df.groupby("ticker")["Volume"].pct_change()

    # TARGET: future return
    df["future_7d_return"] = df.groupby("ticker")["Close"].pct_change(7).shift(-7)

    return df
