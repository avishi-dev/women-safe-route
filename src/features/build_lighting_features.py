"""Experimental degree-based lighting proxy, independent of complaint data."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.cli import GRAPH, PROCESSED, destination, parser, run
from src.features.artifacts import read_graph

DEFAULT_SEED = 42


def build(args):
    if args.seed < 0:
        raise ValueError("--seed must be non-negative")
    graph = read_graph(args.graph)
    nodes = sorted(graph)
    lighting = {node: min(graph.degree(node) / 6.0, 1.0) for node in nodes}
    adjacency = {node: sorted(graph.neighbors(node)) for node in nodes}
    for _ in range(20):
        updated = lighting.copy()
        for node, neighbors in adjacency.items():
            if neighbors:
                updated[node] = 0.6 * lighting[node] + 0.4 * float(
                    np.mean([lighting[n] for n in neighbors])
                )
        lighting = updated

    scores = np.array([lighting[node] for node in nodes])
    # Assign draws by numeric OSM ID, independent of GraphML insertion order.
    scores += np.random.default_rng(args.seed).normal(0, 0.04, size=len(scores))
    scores -= scores.min()
    if scores.max():
        scores /= scores.max()
    pd.DataFrame({"node_id": nodes, "lighting_score": 0.45 + 0.55 * scores}).to_csv(
        destination(args.output), index=False
    )


def main(argv=None):
    cli = parser(
        "Generate experimental lighting from network degree",
        PROCESSED / "node_lighting.csv",
    )
    cli.add_argument("--graph", type=Path, default=GRAPH)
    cli.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run(cli, build, argv)


if __name__ == "__main__":
    main()
