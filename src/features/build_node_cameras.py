from pathlib import Path

import numpy as np
import pandas as pd
import osmnx as ox
from scipy.spatial import cKDTree

GRAPH_PATH = Path("data/graphs/chicago_drive.graphml")
CAMERA_PATH = Path("data/raw/chicago_cameras.csv")
OUTPUT_PATH = Path("data/processed/node_camera_score.csv")

print("Loading road graph...")
G = ox.load_graphml(GRAPH_PATH)

print("Loading camera locations...")
cameras = pd.read_csv(CAMERA_PATH)

graph_nodes = list(G.nodes())

coords = np.array([
    (
        G.nodes[n]["y"],
        G.nodes[n]["x"]
    )
    for n in graph_nodes
])

tree = cKDTree(coords)

camera_score = np.zeros(len(graph_nodes))

# =====================================================
# Larger coverage radius (~700-800m)
# =====================================================

RADIUS = 0.007
SIGMA = RADIUS * 0.7

print("Calculating surveillance coverage...")

for _, row in cameras.iterrows():

    point = np.array([
        row.latitude,
        row.longitude
    ])

    nearby = tree.query_ball_point(
        point,
        r=RADIUS
    )

    if len(nearby) == 0:
        continue

    nearby_coords = coords[nearby]

    distances = np.linalg.norm(
        nearby_coords - point,
        axis=1
    )

    weights = np.exp(
        -(distances ** 2) /
        (2 * SIGMA ** 2)
    )

    camera_score[nearby] += weights

# -----------------------------------------------------
# Normalize
# -----------------------------------------------------

camera_score -= camera_score.min()

camera_score /= (
    camera_score.max() + 1e-9
)

# Slight gamma correction to improve visualization
camera_score = np.power(camera_score, 0.6)

camera_df = pd.DataFrame({

    "node_id": graph_nodes,

    "camera_score": camera_score

})

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

camera_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print(camera_df.head())

print()

print(camera_df.camera_score.describe())

print()

print("Nodes with coverage:",
      (camera_score > 0.01).sum())

print("Saved to", OUTPUT_PATH)