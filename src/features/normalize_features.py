from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler

INPUT_PATH = Path("data/processed/node_features.csv")
OUTPUT_PATH = Path("data/processed/node_features_normalized.csv")

df = pd.read_csv(INPUT_PATH)

node_ids = df["node_id"]

features = df.drop(columns=["node_id"])

scaler = StandardScaler()

normalized = scaler.fit_transform(features)

normalized_df = pd.DataFrame(
    normalized,
    columns=features.columns
)

normalized_df.insert(0, "node_id", node_ids)

normalized_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print(normalized_df.head())