from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import osmnx as ox
from scipy.ndimage import gaussian_filter

# ==========================================================
# Paths
# ==========================================================

GRAPH_PATH = Path("data/graphs/chicago_drive.graphml")
LIGHTING_PATH = Path("data/processed/node_lighting.csv")
OUTPUT_PATH = Path("outputs/chicago_lighting_heatmap.png")

# ==========================================================
# Load graph
# ==========================================================

print("Loading road graph...")

G = ox.load_graphml(GRAPH_PATH)

# ==========================================================
# Load lighting scores
# ==========================================================

print("Loading lighting scores...")

lighting = pd.read_csv(LIGHTING_PATH)

lighting_lookup = lighting.set_index("node_id")

# ==========================================================
# Prepare coordinates
# ==========================================================

xs = []
ys = []
values = []

for node, data in G.nodes(data=True):

    xs.append(data["x"])
    ys.append(data["y"])

    if node in lighting_lookup.index:
        values.append(
            lighting_lookup.loc[node, "lighting_score"]
        )
    else:
        values.append(0.5)

values = np.array(values)

# ==========================================================
# Draw road graph
# ==========================================================

fig, ax = ox.plot_graph(
    G,
    bgcolor="black",
    node_size=0,
    edge_color="#555555",
    edge_linewidth=0.25,
    edge_alpha=0.30,
    show=False,
    close=False
)

# ==========================================================
# Scatter layer
# ==========================================================

scatter = ax.scatter(
    xs,
    ys,
    c=values,
    cmap="viridis",
    s=1,
    alpha=0.25,
    linewidths=0
)

# ==========================================================
# Heatmap layer
# ==========================================================

xmin, xmax = min(xs), max(xs)
ymin, ymax = min(ys), max(ys)

heatmap, _, _ = np.histogram2d(
    xs,
    ys,
    bins=500,
    weights=values
)

heatmap = gaussian_filter(
    heatmap,
    sigma=5
)

ax.imshow(
    heatmap.T,
    extent=[xmin, xmax, ymin, ymax],
    origin="lower",
    cmap="viridis",
    alpha=0.75
)

# ==========================================================
# Colorbar
# ==========================================================

cbar = plt.colorbar(
    scatter,
    ax=ax,
    shrink=0.70,
    pad=0.02
)

cbar.set_label(
    "Lighting Score",
    fontsize=13
)

# ==========================================================
# Title
# ==========================================================

ax.set_title(
    "Street Lighting Quality Across Chicago Road Graph",
    fontsize=22,
    color="white",
    pad=20
)

ax.set_facecolor("black")

plt.tight_layout(rect=[0, 0, 1, 0.96])

# ==========================================================
# Save
# ==========================================================

OUTPUT_PATH.parent.mkdir(exist_ok=True)

plt.savefig(
    OUTPUT_PATH,
    dpi=700,
    bbox_inches="tight",
    facecolor="black"
)

plt.show()