from pathlib import Path
import numpy as np
import pandas as pd
import osmnx as ox
from scipy.spatial import cKDTree

# ==========================================================
# Paths
# ==========================================================

GRAPH_PATH = Path("data/graphs/chicago_drive.graphml")
LIGHTING_PATH = Path("data/raw/chicago_lighting.csv")
OUTPUT_PATH = Path("data/processed/node_lighting.csv")

print("Loading graph...")
G = ox.load_graphml(GRAPH_PATH)

print("Loading lighting complaints...")
lighting = pd.read_csv(LIGHTING_PATH)

lighting = lighting.dropna(subset=["latitude", "longitude"])

# ==========================================================
# Keep ONLY street light outages
# ==========================================================

lighting = lighting[
    lighting["sr_type"] == "Street Light Out Complaint"
].copy()

print("Street light complaints:", len(lighting))

# ==========================================================
# Parse dates
# ==========================================================

lighting["created_date"] = pd.to_datetime(
    lighting["created_date"],
    errors="coerce"
)

today = lighting["created_date"].max()

# ==========================================================
# Status weight
# ==========================================================

def status_weight(status):

    status = str(status).lower()

    if "completed" in status:
        return 0.0

    if "close" in status:
        return 0.0

    if "progress" in status:
        return 0.5

    return 1.0


lighting["status_weight"] = lighting["status"].apply(status_weight)

# ==========================================================
# Time decay
# ==========================================================

days_old = (
    today - lighting["created_date"]
).dt.days.fillna(365)

# complaints lose influence with time

lighting["time_weight"] = np.exp(
    -days_old / 120
)

lighting["weight"] = (
    lighting["status_weight"] *
    lighting["time_weight"]
)

# remove completed complaints

lighting = lighting[
    lighting["weight"] > 0
]

print("Active complaints:", len(lighting))

# ==========================================================
# KDTree
# ==========================================================

graph_nodes = list(G.nodes())

coords = np.array([
    (
        G.nodes[n]["y"],
        G.nodes[n]["x"]
    )
    for n in graph_nodes
])

tree = cKDTree(coords)

# ==========================================================
# Start with perfect lighting
# ==========================================================

lighting_score = np.ones(len(graph_nodes))

RADIUS = 0.0006

SIGMA = RADIUS / 2

print("Projecting complaints...")

for _, row in lighting.iterrows():

    point = [
        float(row.latitude),
        float(row.longitude)
    ]

    nearby = tree.query_ball_point(
        point,
        r=RADIUS
    )

    for idx in nearby:

        d = np.linalg.norm(
            coords[idx] - point
        )

        gaussian = np.exp(
            -(d ** 2) /
            (2 * SIGMA ** 2)
        )

        # each complaint subtracts only a little
        penalty = (
            0.12 *
            row.weight *
            gaussian
        )

        lighting_score[idx] -= penalty

# ==========================================================
# Clamp
# ==========================================================

lighting_score = np.clip(
    lighting_score,
    0,
    1
)

# ==========================================================
# Save
# ==========================================================

df = pd.DataFrame({

    "node_id": graph_nodes,

    "lighting_score": lighting_score

})

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    OUTPUT_PATH,
    index=False
)

print()
print(df.head())
print()
print(df["lighting_score"].describe())
print()
print("Saved to", OUTPUT_PATH)