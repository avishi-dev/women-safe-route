from pathlib import Path
import matplotlib.pyplot as plt
import osmnx as ox

GRAPH_PATH = Path("data/graphs/chicago_drive.graphml")
OUTPUT_PATH = Path("outputs/figures/chicago_road_network.png")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

print("Loading graph...")

G = ox.load_graphml(GRAPH_PATH)

fig, ax = ox.plot_graph(
    G,
    node_size=2,
    edge_linewidth=0.3,
    bgcolor="white",
    show=False,
    close=False
)

plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
plt.close()

print(f"Saved figure to {OUTPUT_PATH}")