from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import umap
import osmnx as ox

GRAPH_PATH = Path("data/graphs/chicago_drive.graphml")
FEATURE_PATH = Path("data/processed/node_features.csv")
EMBEDDING_PATH = Path("data/processed/node_embeddings.pt")

# --------------------------------------------------
# Load graph
# --------------------------------------------------

G = ox.load_graphml(GRAPH_PATH)

# Match the tensor row order in build_pyg_graph.
graph_nodes = sorted(G.nodes())

# --------------------------------------------------
# Load node features
# --------------------------------------------------

features = pd.read_csv(FEATURE_PATH)

feature_lookup = features.set_index("node_id")

crime = []

for node in graph_nodes:

    if node in feature_lookup.index:
        crime.append(
            feature_lookup.loc[node, "total_crimes"]
        )
    else:
        crime.append(0)

crime = pd.Series(crime)

# --------------------------------------------------
# Load embeddings
# --------------------------------------------------

embeddings = torch.load(
    EMBEDDING_PATH,
    weights_only=False
).numpy()

# --------------------------------------------------
# UMAP
# --------------------------------------------------

print("Running UMAP...")

reducer = umap.UMAP(
    n_neighbors=30,
    min_dist=0.1,
    random_state=42
)

if len(embeddings) != len(graph_nodes):
    raise ValueError("Rebuild the embeddings for the current graph before plotting")
embedding_2d = np.asarray(reducer.fit_transform(embeddings))

# --------------------------------------------------
# Plot
# --------------------------------------------------

plt.figure(figsize=(10,10))

plt.scatter(
    embedding_2d[:,0],
    embedding_2d[:,1],
    c=crime,
    cmap="hot",
    s=4
)

plt.colorbar(label="Total Crimes")

plt.title("Embeddings colored by crime count")

plt.tight_layout()

plt.savefig(
    "outputs/node_embeddings_colored.png",
    dpi=300
)

plt.show()