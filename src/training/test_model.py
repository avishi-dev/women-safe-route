from pathlib import Path

import torch

from src.models.gat import WomenSafetyModel

GRAPH_PATH = Path("data/processed/graph_data.pt")

data = torch.load(GRAPH_PATH, weights_only=False)

model = WomenSafetyModel()

prediction, embedding = model(data)

print()

print("Prediction Shape")

print(prediction.shape)

print()

print("Embedding Shape")

print(embedding.shape)