from pathlib import Path

import torch

GRAPH_PATH = Path("data/processed/graph_data.pt")

OUTPUT_PATH = Path("data/processed/masks.pt")

MASK_RATIO = 0.20

data = torch.load(
    GRAPH_PATH,
    weights_only=False
)

torch.manual_seed(42)

mask = torch.rand_like(data.x) < MASK_RATIO

torch.save(mask, OUTPUT_PATH)

print(mask.shape)

print(mask.sum())