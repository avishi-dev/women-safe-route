from pathlib import Path

import torch

from src.models.gat import GraphAutoEncoder
from src.training.mask_features import mask_features
from src.training.loss import reconstruction_loss

GRAPH_PATH = Path("data/processed/graph_data.pt")

data = torch.load(
    GRAPH_PATH,
    weights_only=False
)

original_x = data.x.clone()

masked_x, mask = mask_features(original_x)

data.x = masked_x

model = GraphAutoEncoder()

prediction, embedding = model(data)

loss = reconstruction_loss(
    prediction,
    original_x,
    mask
)

print()

print("Prediction")

print(prediction.shape)

print()

print("Embedding")

print(embedding.shape)

print()

print("Loss")

print(loss.item())