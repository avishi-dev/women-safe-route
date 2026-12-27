from pathlib import Path

import numpy as np
import pandas as pd

from src.cli import GRAPH, PROCESSED, RAW, destination, parser, run
from src.data.portal import STREET_OUTAGE
from src.graph.locations import geographic_graph, locations, weighted_neighbors


def status_weight(status):
    status = str(status).lower()
    if "completed" in status or "close" in status:
        return 0.0
    return 0.5 if "progress" in status else 1.0


DEFAULT_RADIUS = 0.0006


def build(args):
    graph = geographic_graph(args.graph)
    rows = locations(args.input, ("sr_type", "created_date", "status"))
    complaints = rows.loc[rows["sr_type"] == STREET_OUTAGE, :].copy()
    if complaints.empty or pd.isna(complaints["status"].to_numpy()).any():
        raise ValueError(f"{args.input}: expected street light complaints with status")
    dates = pd.Series(
        pd.to_datetime(complaints["created_date"], format="ISO8601"),
        index=complaints.index,
    )
    if dates.isna().any():
        raise ValueError(f"{args.input}: missing created_date")
    reference = dates.max()
    age = (reference - dates).dt.days
    weights = pd.Series(complaints["status"]).map(status_weight) * np.exp(-age / 120)
    scores = np.ones(len(graph))
    active = weights > 0
    neighborhoods = weighted_neighbors(
        graph, complaints[active], args.radius_degrees, 0.5
    )
    for (indices, kernel), weight in zip(neighborhoods, weights[active], strict=True):
        scores[indices] -= 0.12 * weight * kernel

    pd.DataFrame({"node_id": list(graph), "lighting_score": scores.clip(0, 1)}).to_csv(
        destination(args.output), index=False
    )
    return reference.isoformat()


def main(argv=None):
    cli = parser(
        "Score lighting from complaint proximity", PROCESSED / "node_lighting.csv"
    )
    cli.add_argument("--graph", type=Path, default=GRAPH)
    cli.add_argument("--input", type=Path, default=RAW / "chicago_lighting.csv")
    cli.add_argument("--radius-degrees", type=float, default=DEFAULT_RADIUS)
    run(cli, build, argv)


if __name__ == "__main__":
    main()
