from pathlib import Path

import numpy as np
import pandas as pd

from src.cli import GRAPH, PROCESSED, RAW, destination, parser, run
from src.graph.locations import geographic_graph, locations, weighted_neighbors

DEFAULT_RADIUS = 0.007


def build(args):
    graph = geographic_graph(args.graph)
    cameras = locations(args.input)
    scores = np.zeros(len(graph))
    for indices, weights in weighted_neighbors(
        graph, cameras, args.radius_degrees, 0.7
    ):
        scores[indices] += weights
    scores -= scores.min()
    scores /= scores.max() + 1e-9
    pd.DataFrame({"node_id": list(graph), "camera_score": scores**0.6}).to_csv(
        destination(args.output), index=False
    )


def main(argv=None):
    cli = parser(
        "Score camera proximity on road nodes", PROCESSED / "node_camera_score.csv"
    )
    cli.add_argument("--graph", type=Path, default=GRAPH)
    cli.add_argument("--input", type=Path, default=RAW / "chicago_cameras.csv")
    cli.add_argument("--radius-degrees", type=float, default=DEFAULT_RADIUS)
    run(cli, build, argv)


if __name__ == "__main__":
    main()
