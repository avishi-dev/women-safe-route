from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import osmnx as ox
import pandas as pd
from matplotlib.colors import Normalize

GRAPH_PATH = "data/graphs/chicago_drive.graphml"
SCORE_PATH = "data/processed/node_safety_score.csv"

print("Loading graph...")
G = ox.load_graphml(GRAPH_PATH)

print("Loading scores...")
scores = pd.read_csv(SCORE_PATH)

# -------------------------------
# KEEP NODE IDS AS INTEGERS
# -------------------------------

score_lookup = dict(
    zip(
        scores["node_id"],
        scores["safety_score"]
    )
)

xs = []
ys = []
values = []

for node, data in G.nodes(data=True):

    if node not in score_lookup:
        continue

    xs.append(float(data["x"]))
    ys.append(float(data["y"]))
    values.append(score_lookup[node])

values = np.array(values)

print("Matched nodes:", len(values))

# -------------------------------
# Stretch colour scale
# -------------------------------

vmin = np.percentile(values,5)
vmax = np.percentile(values,95)

fig, ax = ox.plot_graph(
    G,
    bgcolor="black",
    node_size=0,
    edge_color="#E0E0E0",
    edge_alpha=0.35,
    edge_linewidth=0.35,
    show=False,
    close=False
)

scatter = ax.scatter(
    xs,
    ys,
    c=values,
    cmap="RdYlGn",
    norm=Normalize(vmin=vmin,vmax=vmax),
    s=8,
    alpha=0.95,
    linewidths=0,
    zorder=5
)

cbar = plt.colorbar(
    scatter,
    ax=ax,
    shrink=0.75
)

cbar.set_label("Women's Safety Score")

ax.set_title(
    "Women's Safety Index Across Chicago",
    color="white",
    fontsize=22
)

plt.tight_layout()

Path("outputs").mkdir(exist_ok=True)

plt.savefig(
    "outputs/chicago_safety_map.png",
    dpi=700,
    bbox_inches="tight",
    facecolor="black"
)

plt.show()