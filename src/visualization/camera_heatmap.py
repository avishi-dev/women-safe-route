from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import osmnx as ox

GRAPH_PATH = Path("data/graphs/chicago_drive.graphml")
CAMERA_PATH = Path("data/processed/node_camera_score.csv")

print("Loading graph...")
G = ox.load_graphml(GRAPH_PATH)

camera = pd.read_csv(CAMERA_PATH)

lookup = camera.set_index("node_id")["camera_score"]

xs = []
ys = []
values = []

for node, data in G.nodes(data=True):

    xs.append(data["x"])
    ys.append(data["y"])

    values.append(
        lookup.get(node, 0)
    )

values = np.array(values)

# only draw nodes that actually have some coverage
mask = values > 0.01

fig, ax = ox.plot_graph(
    G,
    bgcolor="black",
    node_size=0,
    edge_color="#E6E6E6",      # light grey roads
    edge_alpha=0.35,
    edge_linewidth=0.45,
    show=False,
    close=False
)

scatter = ax.scatter(
    np.array(xs)[mask],
    np.array(ys)[mask],
    c=values[mask],
    cmap="viridis",
    s=20,
    alpha=0.95,
    edgecolors="white",
    linewidths=0.15,
    zorder=5
)

plt.colorbar(
    scatter,
    ax=ax,
    shrink=0.75,
    label="Camera Coverage Score"
)

ax.set_title(
    "Road Nodes Covered by Surveillance Cameras",
    fontsize=22,
    color="white"
)

ax.set_facecolor("black")

plt.tight_layout()

Path("outputs").mkdir(exist_ok=True)

plt.savefig(
    "outputs/chicago_camera_heatmap.png",
    dpi=700,
    bbox_inches="tight",
    facecolor="black"
)

plt.show()