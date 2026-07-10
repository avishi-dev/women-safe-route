from pathlib import Path

import torch
from torch.optim import Adam

from src.models.gat import GraphAutoEncoder
from src.training.mask_features import mask_nodes
from src.training.loss import reconstruction_loss

GRAPH_PATH = Path("data/processed/graph_data.pt")

data = torch.load(
    GRAPH_PATH,
    weights_only=False
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = GraphAutoEncoder().to(device)

data = data.to(device)

optimizer = Adam(
    model.parameters(),
    lr=0.001
)

best_loss = float("inf")

Path("outputs").mkdir(exist_ok=True)

EPOCHS = 100

for epoch in range(EPOCHS):

    model.train()

    original_x = data.x.clone()

    masked_x, node_mask = mask_nodes(
        original_x,
        mask_ratio=0.20
    )

    masked_x = masked_x.to(device)
    node_mask = node_mask.to(device)

    data.x = masked_x

    prediction, embedding = model(data)

    loss = reconstruction_loss(
        prediction,
        original_x,
        node_mask
    )

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if loss.item() < best_loss:

        best_loss = loss.item()

        torch.save(
            model.state_dict(),
            "outputs/best_graph_autoencoder.pt"
        )

    if epoch % 10 == 0:

        print(
            f"Epoch {epoch:03d} | Loss {loss.item():.6f}"
        )

print()

print("Best Loss:", best_loss)