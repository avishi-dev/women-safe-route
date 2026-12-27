from pathlib import Path

from src.visualization.plotting import draw_heatmap, plot_parser, render


def plot(args):
    draw_heatmap(
        args,
        column="lighting_score",
        label="Lighting Score",
        title="Lighting proxy across the Chicago road graph",
        palette="viridis",
        size=1,
        alpha=0.25,
        glow=0.75,
        title_size=22,
    )


def main(argv=None):
    cli = plot_parser(
        "Lighting heatmap", Path("outputs/chicago_lighting_heatmap.png"), 700
    )
    cli.add_argument(
        "--input", type=Path, default=Path("data/processed/node_lighting.csv")
    )
    render(cli, plot, argv)


if __name__ == "__main__":
    main()
