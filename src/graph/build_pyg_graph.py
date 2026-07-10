from pathlib import Path

import osmnx as ox
import pandas as pd
import torch
from torch_geometric.data import Data

GRAPH_PATH = Path("data/graphs/chicago_drive.graphml")
FEATURE_PATH = Path("data/processed/node_features_normalized.csv")
LABEL_PATH = Path("data/processed/node_labels.csv")

OUTPUT_PATH = Path("data/processed/graph_data.pt")

G = ox.load_graphml(GRAPH_PATH)

features = pd.read_csv(FEATURE_PATH)
labels = pd.read_csv(LABEL_PATH)

node_ids = list(G.nodes())

node_to_idx = {
    n: i
    for i, n in enumerate(node_ids)
}

feature_lookup = features.set_index("node_id")
label_lookup = labels.set_index("node_id")

feature_cols = [
    "total_crimes",
    "night_crimes",
    "day_crimes",
    "weekday_crimes",
    "weekend_crimes",
    "recent_30_days",
    "recent_365_days"
]

x = []
y = []

for node in node_ids:

    if node in feature_lookup.index:

        x.append(
            feature_lookup.loc[node, feature_cols].values
        )

        y.append(
            label_lookup.loc[node, "safety_score"]
        )

    else:

        x.append([0]*len(feature_cols))
        y.append(1.0)

edges = []

for u, v in G.edges():

    edges.append([
        node_to_idx[u],
        node_to_idx[v]
    ])

x = torch.tensor(x, dtype=torch.float)

y = torch.tensor(y, dtype=torch.float).view(-1,1)

edge_index = torch.tensor(edges).t().contiguous()

data = Data(
    x=x,
    edge_index=edge_index,
    y=y
)

torch.save(data, OUTPUT_PATH)

print(data)