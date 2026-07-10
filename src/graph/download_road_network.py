import os
from pathlib import Path

import osmnx as ox

# -----------------------------
# Configuration
# -----------------------------

CITY = "Chicago, Illinois, USA"

GRAPH_DIR = Path("data/graphs")
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

GRAPH_PATH = GRAPH_DIR / "chicago_drive.graphml"

# -----------------------------
# Download Road Network
# -----------------------------

print(f"Downloading road network for {CITY}...")

G = ox.graph_from_place(
    CITY,
    network_type="drive",
    simplify=True
)

print("Download complete.")

print(f"\nNumber of nodes: {len(G.nodes)}")
print(f"Number of edges: {len(G.edges)}")

ox.save_graphml(G, GRAPH_PATH)

print(f"\nSaved graph to:\n{GRAPH_PATH}")