from pathlib import Path

import pandas as pd
import osmnx as ox

# ------------------------------------
# Paths
# ------------------------------------

GRAPH_PATH = Path("data/graphs/chicago_drive.graphml")
CRIME_PATH = Path("data/raw/chicago_crime_2021_present.csv")

OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "node_crime_events.csv"

# ------------------------------------
# Load graph
# ------------------------------------

print("Loading graph...")
G = ox.load_graphml(GRAPH_PATH)

# ------------------------------------
# Load crime data
# ------------------------------------

print("Loading crime data...")

df = pd.read_csv(CRIME_PATH)

df = df.dropna(subset=["latitude", "longitude"])

# ------------------------------------
# Find nearest road node
# ------------------------------------

print("Projecting crimes onto road network...")

df["node_id"] = ox.distance.nearest_nodes(
    G,
    X=df["longitude"].to_numpy(),
    Y=df["latitude"].to_numpy()
)

# ------------------------------------
# Keep required columns
# ------------------------------------

df = df[
    [
        "node_id",
        "date",
        "primary_type",
        "latitude",
        "longitude"
    ]
]

# ------------------------------------
# Save
# ------------------------------------

df.to_csv(OUTPUT_PATH, index=False)

print("\nDone.")

print(df.head())

print(f"\nSaved to {OUTPUT_PATH}")

print(f"\nTotal Crime Events: {len(df):,}")