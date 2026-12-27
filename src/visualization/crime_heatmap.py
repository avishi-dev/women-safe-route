from pathlib import Path

from src.visualization.plotting import draw_heatmap, plot_parser, render


def plot(args):
    draw_heatmap(
        args,
        column="total_crimes",
        label="Crime Intensity (log scale)",
        title="Crime Intensity Projected onto Chicago Road Graph",
        palette="inferno",
        size=6,
        alpha=0.85,
        glow=0.45,
        title_size=24,
    )


def main(argv=None):
    cli = plot_parser("Crime heatmap", Path("outputs/chicago_crime_heatmap.png"), 700)
    cli.add_argument(
        "--input", type=Path, default=Path("data/processed/node_features.csv")
    )
    render(cli, plot, argv)


if __name__ == "__main__":
    main()
