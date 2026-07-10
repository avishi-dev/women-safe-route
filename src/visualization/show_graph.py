from pathlib import Path

import matplotlib.pyplot as plt
import osmnx as ox

GRAPH_PATH = Path("data/graphs/chicago_drive.graphml")

print("Loading graph...")

G = ox.load_graphml(GRAPH_PATH)

print()

print(f"Nodes : {len(G.nodes())}")
print(f"Edges : {len(G.edges())}")

fig, ax = ox.plot_graph(
    G,
    bgcolor="white",
    node_color="royalblue",
    node_size=2,
    edge_color="black",
    edge_linewidth=0.3,
    show=False,
    close=False
)

plt.title(
    "Chicago Road Graph\n29,703 Nodes • 77,645 Edges",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    "outputs/chicago_graph.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()