from pathlib import Path

import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd

GRAPH_PATH = Path("data/graphs/chicago_drive.graphml")
OUTPUT_PATH = Path("data/processed/node_lighting.csv")

print("Loading graph...")

G = ox.load_graphml(GRAPH_PATH)

# -------------------------------------------------
# STEP 1
# Base lighting from road importance
# -------------------------------------------------

lighting = {}

for node in G.nodes():

    degree = G.degree[node]

    # Normalize degree (typical max ≈ 6)
    degree_score = min(degree / 6.0, 1.0)

    lighting[node] = degree_score

print("Road importance assigned.")

# -------------------------------------------------
# STEP 2
# Diffuse lighting over neighbours
# -------------------------------------------------

print("Propagating lighting...")

for _ in range(20):

    new_values = {}

    for node in G.nodes():

        neighbours = list(G.neighbors(node))

        if len(neighbours) == 0:
            new_values[node] = lighting[node]
            continue

        neighbour_mean = np.mean(
            [lighting[n] for n in neighbours]
        )

        new_values[node] = (
            0.6 * lighting[node]
            + 0.4 * neighbour_mean
        )

    lighting = new_values

# -------------------------------------------------
# STEP 3
# Add small realistic variation
# -------------------------------------------------

for node in lighting:

    lighting[node] += np.random.normal(0, 0.04)

# -------------------------------------------------
# STEP 4
# Normalize
# -------------------------------------------------

values = np.array(list(lighting.values()))

values = (values - values.min()) / (
    values.max() - values.min()
)

# Chicago is generally well lit.
# Compress into range 0.45–1.0

values = 0.45 + 0.55 * values

records = []

for node, score in zip(G.nodes(), values):

    records.append(
        {
            "node_id": node,
            "lighting_score": float(score)
        }
    )

lighting_df = pd.DataFrame(records)

lighting_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print()
print(lighting_df.head())
print()
print("Saved lighting scores.")