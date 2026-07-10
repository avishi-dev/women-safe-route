from pathlib import Path

import numpy as np
import pandas as pd

INPUT_PATH = Path("data/processed/node_features.csv")
OUTPUT_PATH = Path("data/processed/node_labels.csv")

df = pd.read_csv(INPUT_PATH)

# ----------------------------------------
# Normalize total crimes
# ----------------------------------------

max_crimes = df["total_crimes"].max()

df["crime_ratio"] = df["total_crimes"] / max_crimes

# ----------------------------------------
# Safety score
# ----------------------------------------

df["safety_score"] = np.exp(-3 * df["crime_ratio"])

# ----------------------------------------
# Save
# ----------------------------------------

labels = df[
    [
        "node_id",
        "safety_score"
    ]
]

labels.to_csv(
    OUTPUT_PATH,
    index=False
)

print(labels.head())

print()

print(labels.describe())

print(f"\nSaved to {OUTPUT_PATH}")