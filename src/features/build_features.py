from pathlib import Path

import pandas as pd
import numpy as np

# ------------------------------------
# Paths
# ------------------------------------

INPUT_PATH = Path("data/processed/node_crime_events.csv")
OUTPUT_PATH = Path("data/processed/node_features.csv")

# ------------------------------------
# Load data
# ------------------------------------

print("Loading node crime events...")

df = pd.read_csv(INPUT_PATH)

# ------------------------------------
# Convert datetime
# ------------------------------------

df["date"] = pd.to_datetime(df["date"])

# ------------------------------------
# Time Features
# ------------------------------------

df["hour"] = df["date"].dt.hour

df["weekday"] = df["date"].dt.weekday

today = df["date"].max()

# ------------------------------------
# Night Crimes
# ------------------------------------

df["night"] = (
    (df["hour"] >= 18) |
    (df["hour"] < 6)
).astype(int)

# ------------------------------------
# Day Crimes
# ------------------------------------

df["day"] = (
    (df["hour"] >= 6) &
    (df["hour"] < 18)
).astype(int)

# ------------------------------------
# Weekend Crimes
# ------------------------------------

df["weekend"] = (
    df["weekday"] >= 5
).astype(int)

# ------------------------------------
# Weekday Crimes
# ------------------------------------

df["weekday_flag"] = (
    df["weekday"] < 5
).astype(int)

# ------------------------------------
# Recent Crimes
# ------------------------------------

df["recent_30"] = (
    df["date"] >= today - pd.Timedelta(days=30)
).astype(int)

df["recent_365"] = (
    df["date"] >= today - pd.Timedelta(days=365)
).astype(int)

# ------------------------------------
# Aggregate
# ------------------------------------

features = (
    df.groupby("node_id")
    .agg(
        total_crimes=("node_id", "size"),
        night_crimes=("night", "sum"),
        day_crimes=("day", "sum"),
        weekday_crimes=("weekday_flag", "sum"),
        weekend_crimes=("weekend", "sum"),
        recent_30_days=("recent_30", "sum"),
        recent_365_days=("recent_365", "sum")
    )
    .reset_index()
)

# ------------------------------------
# Save
# ------------------------------------

features.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nDone.\n")

print(features.head())

print()

print(features.describe())

print(f"\nSaved to {OUTPUT_PATH}")