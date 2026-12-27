from pathlib import Path

import numpy as np
import pandas as pd

from src.cli import destination, parser, run
from src.features.artifacts import (
    GRAPH,
    PROCESSED,
    check_coverage,
    read_counts,
    read_graph,
    read_nodes,
)


def build_safety_score(
    directory: Path = PROCESSED, graph_path: Path = GRAPH, *, output: Path | None = None
) -> pd.DataFrame:
    """Apply the existing exploratory proxy only to nodes with recorded events."""
    counts = read_counts(directory)["total_crimes"]
    lighting_path = directory / "node_lighting.csv"
    camera_path = directory / "node_camera_score.csv"
    lighting = read_nodes(lighting_path, ("lighting_score",), score=True)
    cameras = read_nodes(camera_path, ("camera_score",), score=True)

    # Both infrastructure writers cover the road graph, including event-free nodes.
    graph_ids = pd.Index(read_graph(graph_path).nodes)
    check_coverage(lighting_path, lighting.index, graph_ids)
    check_coverage(camera_path, cameras.index, graph_ids)
    unknown = counts.index.difference(graph_ids)
    if len(unknown):
        raise ValueError(f"node_features.csv: node_id {unknown[0]} outside graph")

    scores = counts.to_frame("crime_count")
    scores["lighting_score"] = 0.75 + 0.25 * lighting["lighting_score"]
    scores["camera_score"] = cameras["camera_score"] ** 0.8

    crime = np.log1p(counts)
    span = crime.max() - crime.min()
    # A constant count has no relative hotspot contrast.
    scores["crime_score"] = ((crime - crime.min()) / span) ** 2.8 if span else 0.0
    scores["safety_score"] = np.clip(
        0.65
        + 0.18 * scores["lighting_score"]
        + 0.12 * scores["camera_score"]
        - 0.35 * scores["crime_score"],
        0,
        1,
    )

    scores.to_csv(destination(output or directory / "node_safety_score.csv"))
    return scores


def main(argv=None):
    cli = parser("Build safety score", PROCESSED / "node_safety_score.csv")
    cli.add_argument(
        "--directory",
        type=Path,
        default=PROCESSED,
        help="Processed CSV input directory",
    )
    cli.add_argument("--graph", type=Path, default=GRAPH)
    cli.set_defaults(
        inputs=("node_lighting.csv", "node_camera_score.csv", "node_features.csv")
    )
    run(
        cli,
        lambda args: build_safety_score(
            directory=args.directory, graph_path=args.graph, output=args.output
        ),
        argv,
    )


if __name__ == "__main__":
    main()
