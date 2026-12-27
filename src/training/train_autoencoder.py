import logging

import torch
from torch.optim import Adam

from src.cli import OUTPUTS, destination, positive, run
from src.training.inputs import graph_parser, load_graph, ratio


def train(args):
    from src.models.gat import GraphAutoEncoder
    from src.training.loss import reconstruction_loss
    from src.training.mask_features import mask_nodes

    data = load_graph(args.graph)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Use --device cpu")
    model = GraphAutoEncoder().to(device)
    data = data.to(device)
    optimizer = Adam(model.parameters(), lr=0.001)
    best_loss = float("inf")

    for epoch in range(args.epochs):
        model.train()
        original_x = data.x
        if not isinstance(original_x, torch.Tensor):
            raise ValueError("Missing graph features")
        original_x = original_x.clone()
        masked_x, node_mask = mask_nodes(original_x, mask_ratio=args.mask_ratio)
        data.x = masked_x.to(device)
        prediction, _ = model(data)
        loss = reconstruction_loss(prediction, original_x, node_mask.to(device))
        if not torch.isfinite(loss):
            raise ValueError(
                f"Non-finite loss at epoch {epoch}. Check graph and --mask-ratio"
            )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            torch.save(model.state_dict(), destination(args.output))
        if epoch % 10 == 0:
            logging.info("epoch=%d loss=%.6f", epoch, loss.item())


def main(argv=None):
    cli = graph_parser(
        "Train the graph autoencoder", OUTPUTS / "best_graph_autoencoder.pt"
    )
    cli.add_argument("--epochs", type=positive, default=100)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--mask-ratio", type=ratio, default=0.20)
    cli.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    run(cli, train, argv)


if __name__ == "__main__":
    main()
