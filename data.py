from datasets import load_dataset
import pandas as pd

# Load dataset with explicit config
dataset = load_dataset(
    "gtfintechlab/financial_phrasebank_sentences_allagree",
    "5768"
)

# Convert to pandas
df = dataset["train"].to_pandas()

# Rename columns for clarity
df = df.rename(columns={
    "sentence": "text",
    "label": "label"
})

# Map labels to sentiment
label_map = {0: "negative", 1: "neutral", 2: "positive"}
df["sentiment"] = df["label"].map(label_map)

# Save to CSV
df.to_csv("data/raw/financial_sentiment.csv", index=False)

print(df.head())
print("\nSaved rows:", len(df))
