from pathlib import Path

import torch

from src.models.gat import GraphAutoEncoder

GRAPH_PATH = Path("data/processed/graph_data.pt")

data = torch.load(
    GRAPH_PATH,
    weights_only=False
)

model = GraphAutoEncoder()

model.load_state_dict(
    torch.load(
        "outputs/best_graph_autoencoder.pt",
        weights_only=False
    )
)

model.eval()

with torch.no_grad():

    _, embeddings = model(data)

torch.save(
    embeddings,
    "data/processed/node_embeddings.pt"
)

print("Embedding shape:", embeddings.shape)