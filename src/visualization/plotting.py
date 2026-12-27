"""Shared controls for explicit, headless-by-default plot commands."""

from pathlib import Path

from src.cli import GRAPH, parser, positive, run
from src.features.artifacts import read_nodes


def plot_parser(description, output: Path, dpi: int):
    cli = parser(description, output)
    cli.add_argument("--graph", type=Path, default=GRAPH)
    cli.add_argument("--dpi", type=positive, default=dpi)
    cli.add_argument("--show", action="store_true", help="Open the figure after saving")
    return cli


def read_values(path: Path, column: str, graph):
    rows = read_nodes(path, (column,), score=column.endswith("_score"))
    if len(rows.index.difference(list(graph))):
        raise ValueError(f"{path}: node IDs outside the road graph")
    if (rows[column] < 0).any():
        raise ValueError(f"{path}: expected non-negative {column}")
    return rows


def render(cli, plot, argv):
    def action(args):
        import matplotlib

        if not args.show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if args.output.suffix.lower() not in {".png", ".jpg", ".jpeg", ".svg", ".pdf"}:
            raise ValueError(
                "--output requires a .png, .jpg, .jpeg, .svg or .pdf extension"
            )
        existing = set(plt.get_fignums())
        try:
            plot(args)
        finally:
            for number in set(plt.get_fignums()).difference(existing):
                plt.close(number)

    run(cli, action, argv)


def draw_heatmap(args, *, column, palette, label, title, size, alpha, glow, title_size):
    """Overlay node values and their smoothed histogram on a road network."""
    import matplotlib.pyplot as plt
    import numpy as np
    import osmnx as ox
    from scipy.ndimage import gaussian_filter

    from src.cli import destination
    from src.graph.locations import geographic_graph

    graph = geographic_graph(args.graph)
    values = read_values(args.input, column, graph)
    if column.endswith("_score") and len(values) != len(graph):
        raise ValueError(f"{args.input}: expected {column} for every graph node")
    xs = [attrs["x"] for _, attrs in graph.nodes(data=True)]
    ys = [attrs["y"] for _, attrs in graph.nodes(data=True)]
    weights = values.reindex(list(graph), fill_value=0)[column].to_numpy()
    if not column.endswith("_score"):
        weights = np.log1p(weights)
    fig, ax = ox.plot_graph(
        graph,
        bgcolor="black",
        node_size=0,
        edge_color="#555555",
        edge_linewidth=0.25,
        edge_alpha=0.30,
        show=False,
        close=False,
    )
    scatter = ax.scatter(
        xs, ys, c=weights, cmap=palette, s=size, alpha=alpha, linewidths=0
    )
    bins, xedges, yedges = np.histogram2d(xs, ys, bins=500, weights=weights)
    ax.imshow(
        gaussian_filter(bins, sigma=5).T,
        extent=(xedges[0], xedges[-1], yedges[0], yedges[-1]),
        origin="lower",
        cmap=palette,
        alpha=glow,
    )
    bar = fig.colorbar(scatter, ax=ax, shrink=0.70, pad=0.02)
    bar.set_label(label, fontsize=13)
    ax.set_title(title, fontsize=title_size, color="white", pad=20)
    ax.set_facecolor("black")
    fig.tight_layout()
    fig.savefig(
        destination(args.output), dpi=args.dpi, bbox_inches="tight", facecolor="black"
    )
    if args.show:
        plt.show()
