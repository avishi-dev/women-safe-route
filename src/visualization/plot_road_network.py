from pathlib import Path

from src.cli import destination
from src.graph.locations import geographic_graph
from src.visualization.plotting import plot_parser, render


def plot(args):
    import matplotlib.pyplot as plt
    import osmnx as ox

    G = geographic_graph(args.graph)
    fig, ax = ox.plot_graph(
        G, node_size=2, edge_linewidth=0.3, bgcolor="white", show=False, close=False
    )
    plt.savefig(destination(args.output), dpi=args.dpi, bbox_inches="tight")
    if args.show:
        plt.show()


def main(argv=None):
    cli = plot_parser(
        "Plot road network", Path("outputs/figures/chicago_road_network.png"), 300
    )
    render(cli, plot, argv)


if __name__ == "__main__":
    main()
