from pathlib import Path

import torch

from src.cli import OUTPUTS, PROCESSED, destination, run
from src.training.inputs import graph_parser, load_graph, load_weights


def extract(args):
    from src.models.gat import GraphAutoEncoder

    data = load_graph(args.graph)
    weights = load_weights(args.checkpoint)
    if not isinstance(weights, dict):
        raise ValueError(f"{args.checkpoint}: expected a model state dictionary")
    model = GraphAutoEncoder()
    model.load_state_dict(weights)
    model.eval()
    with torch.inference_mode():
        _, embeddings = model(data)
    torch.save(embeddings, destination(args.output))


def main(argv=None):
    cli = graph_parser(
        "Extract node embeddings on CPU", PROCESSED / "node_embeddings.pt"
    )
    cli.add_argument(
        "--checkpoint", type=Path, default=OUTPUTS / "best_graph_autoencoder.pt"
    )
    run(cli, extract, argv)


if __name__ == "__main__":
    main()
