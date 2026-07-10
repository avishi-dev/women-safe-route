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
FEATURE_PATH = Path("data/processed/node_features.csv")
OUTPUT_PATH = Path("outputs/chicago_crime_heatmap.png")

# ==========================================================
# Load graph
# ==========================================================

print("Loading road graph...")

G = ox.load_graphml(GRAPH_PATH)

# ==========================================================
# Load crime features
# ==========================================================

print("Loading node features...")

features = pd.read_csv(FEATURE_PATH)

feature_lookup = features.set_index("node_id")

# ==========================================================
# Get node coordinates and crime values
# ==========================================================

xs = []
ys = []
crime = []

for node, data in G.nodes(data=True):

    xs.append(data["x"])
    ys.append(data["y"])

    if node in feature_lookup.index:
        crime.append(feature_lookup.loc[node, "total_crimes"])
    else:
        crime.append(0)

crime = np.log1p(np.array(crime))

# ==========================================================
# Create road network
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
# Scatter plot
# ==========================================================

scatter = ax.scatter(
    xs,
    ys,
    c=crime,
    cmap="inferno",
    s=6,
    alpha=0.85,
    linewidths=0
)

# ==========================================================
# Gaussian glow (fake heatmap)
# ==========================================================

xmin, xmax = min(xs), max(xs)
ymin, ymax = min(ys), max(ys)

heatmap, xedges, yedges = np.histogram2d(
    xs,
    ys,
    bins=500,
    weights=crime
)

heatmap = gaussian_filter(
    heatmap,
    sigma=5
)

ax.imshow(
    heatmap.T,
    extent=[xmin, xmax, ymin, ymax],
    origin="lower",
    cmap="inferno",
    alpha=0.45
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
    "Crime Intensity (log scale)",
    fontsize=13
)

# ==========================================================
# Title
# ==========================================================

ax.set_title(
    "Crime Intensity Projected onto Chicago Road Graph",
    fontsize=24,
    color="white",
    pad=20
)

ax.set_facecolor("black")

plt.tight_layout()

# ==========================================================
# Save
# ==========================================================

plt.savefig(
    OUTPUT_PATH,
    dpi=700,
    bbox_inches="tight",
    facecolor="black"
)

plt.show()