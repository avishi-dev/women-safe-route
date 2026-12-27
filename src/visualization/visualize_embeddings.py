from pathlib import Path

from src.cli import destination
from src.graph.locations import geographic_graph
from src.visualization.plotting import plot_parser, read_values, render


def plot(args):
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    from src.training.inputs import load_weights

    G = geographic_graph(args.graph)
    # Match the tensor row order in build_pyg_graph.
    graph_nodes = sorted(G.nodes())
    counts = read_values(args.input, "total_crimes", G)
    crime = counts.reindex(graph_nodes, fill_value=0)["total_crimes"].to_numpy()

    embeddings = load_weights(args.embeddings)
    if (
        not isinstance(embeddings, torch.Tensor)
        or embeddings.ndim != 2
        or not torch.isfinite(embeddings).all()
    ):
        raise ValueError(f"{args.embeddings}: expected a finite node embedding matrix")
    if not embeddings.is_floating_point() or not embeddings.shape[1]:
        raise ValueError("Expected non-empty floating point embedding vectors")
    embeddings = embeddings.detach().numpy()

    if len(embeddings) != len(graph_nodes):
        raise ValueError("Rebuild the embeddings for the current graph before plotting")
    if len(graph_nodes) < 4:
        raise ValueError("UMAP needs at least four nodes for this 2-D plot")

    import umap

    reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=args.seed)
    embedding_2d = np.asarray(reducer.fit_transform(embeddings))
    plt.figure(figsize=(10, 10))
    plt.scatter(embedding_2d[:, 0], embedding_2d[:, 1], c=crime, cmap="hot", s=4)
    plt.colorbar(label="Total Crimes")
    plt.title("Embeddings colored by crime count")
    plt.tight_layout()
    plt.savefig(destination(args.output), dpi=args.dpi)
    if args.show:
        plt.show()


def main(argv=None):
    cli = plot_parser(
        "Visualize embeddings", Path("outputs/node_embeddings_colored.png"), 300
    )
    cli.add_argument(
        "--input", type=Path, default=Path("data/processed/node_features.csv")
    )
    cli.add_argument(
        "--embeddings", type=Path, default=Path("data/processed/node_embeddings.pt")
    )
    cli.add_argument("--seed", type=int, default=42)
    render(cli, plot, argv)


if __name__ == "__main__":
    main()
