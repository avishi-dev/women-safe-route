from pathlib import Path

from src.cli import destination
from src.graph.locations import geographic_graph
from src.visualization.plotting import plot_parser, render


def plot(args):
    import matplotlib.pyplot as plt
    import osmnx as ox

    G = geographic_graph(args.graph)
    fig, ax = ox.plot_graph(
        G,
        bgcolor="white",
        node_color="royalblue",
        node_size=2,
        edge_color="black",
        edge_linewidth=0.3,
        show=False,
        close=False,
    )
    plt.title(
        f"Chicago Road Graph\n{len(G)} Nodes • {G.number_of_edges()} Edges", fontsize=18
    )
    plt.tight_layout()
    plt.savefig(destination(args.output), dpi=args.dpi, bbox_inches="tight")
    if args.show:
        plt.show()


def main(argv=None):
    cli = plot_parser("Show graph", Path("outputs/chicago_graph.png"), 600)
    render(cli, plot, argv)


if __name__ == "__main__":
    main()
