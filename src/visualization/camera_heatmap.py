from pathlib import Path

from src.cli import destination
from src.graph.locations import geographic_graph
from src.visualization.plotting import plot_parser, read_values, render


def plot(args):
    import matplotlib.pyplot as plt
    import numpy as np
    import osmnx as ox

    G = geographic_graph(args.graph)
    cameras = read_values(args.input, "camera_score", G)
    if len(cameras) != len(G):
        raise ValueError(f"{args.input}: expected camera scores for every graph node")
    xs = [attrs["x"] for _, attrs in G.nodes(data=True)]
    ys = [attrs["y"] for _, attrs in G.nodes(data=True)]
    values = cameras.reindex(list(G))["camera_score"].to_numpy()
    mask = values > 0.01
    fig, ax = ox.plot_graph(
        G,
        bgcolor="black",
        node_size=0,
        edge_color="#E6E6E6",  # light grey roads
        edge_alpha=0.35,
        edge_linewidth=0.45,
        show=False,
        close=False,
    )
    scatter = ax.scatter(
        np.array(xs)[mask],
        np.array(ys)[mask],
        c=values[mask],
        cmap="viridis",
        s=20,
        alpha=0.95,
        edgecolors="white",
        linewidths=0.15,
        zorder=5,
    )
    plt.colorbar(scatter, ax=ax, shrink=0.75, label="Camera Coverage Score")
    ax.set_title(
        "Road Nodes Covered by Surveillance Cameras", fontsize=22, color="white"
    )
    ax.set_facecolor("black")
    plt.tight_layout()
    plt.savefig(
        destination(args.output), dpi=args.dpi, bbox_inches="tight", facecolor="black"
    )
    if args.show:
        plt.show()


def main(argv=None):
    cli = plot_parser("Camera heatmap", Path("outputs/chicago_camera_heatmap.png"), 700)
    cli.add_argument(
        "--input", type=Path, default=Path("data/processed/node_camera_score.csv")
    )
    render(cli, plot, argv)


if __name__ == "__main__":
    main()
