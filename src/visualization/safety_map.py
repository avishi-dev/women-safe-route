from pathlib import Path

from src.cli import destination
from src.graph.locations import geographic_graph
from src.visualization.plotting import plot_parser, read_values, render


def plot(args):
    import matplotlib.pyplot as plt
    import numpy as np
    import osmnx as ox
    from matplotlib.colors import Normalize

    G = geographic_graph(args.graph)
    scores = read_values(args.input, "safety_score", G)
    xs = [G.nodes[node]["x"] for node in scores.index]
    ys = [G.nodes[node]["y"] for node in scores.index]
    values = scores["safety_score"].to_numpy()
    vmin = np.percentile(values, 5)
    vmax = np.percentile(values, 95)
    fig, ax = ox.plot_graph(
        G,
        bgcolor="black",
        node_size=0,
        edge_color="#E0E0E0",
        edge_alpha=0.35,
        edge_linewidth=0.35,
        show=False,
        close=False,
    )
    scatter = ax.scatter(
        xs,
        ys,
        c=values,
        cmap="RdYlGn",
        norm=Normalize(vmin=vmin, vmax=vmax),
        s=8,
        alpha=0.95,
        linewidths=0,
        zorder=5,
    )
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.75)
    cbar.set_label("Proxy score")
    ax.set_title("Exploratory Chicago safety proxy", color="white", fontsize=22)
    plt.tight_layout()
    plt.savefig(
        destination(args.output), dpi=args.dpi, bbox_inches="tight", facecolor="black"
    )
    if args.show:
        plt.show()


def main(argv=None):
    cli = plot_parser("Safety map", Path("outputs/chicago_safety_map.png"), 700)
    cli.add_argument(
        "--input", type=Path, default=Path("data/processed/node_safety_score.csv")
    )
    render(cli, plot, argv)


if __name__ == "__main__":
    main()
