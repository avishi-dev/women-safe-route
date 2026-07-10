from pathlib import Path

import torch

from src.training.mask_features import mask_nodes

GRAPH_PATH = Path("data/processed/graph_data.pt")

data = torch.load(
    GRAPH_PATH,
    weights_only=False
)

print("Original\n")

print(data.x[:5])

masked_x, node_mask = mask_nodes(
    data.x
)

print("\nMasked\n")

print(masked_x[:5])

print("\nMasked Nodes")

print(node_mask.sum().item())