from pathlib import Path

import pandas as pd

from src.cli import GRAPH, PROCESSED, RAW, destination, parser, run
from src.graph.locations import geographic_graph, locations


def project(args):
    import osmnx as ox

    graph = geographic_graph(args.graph)
    events = locations(args.input, ("date", "primary_type"))
    if events[["date", "primary_type"]].isna().to_numpy().any():
        raise ValueError(f"{args.input}: missing date or primary_type")
    dates = pd.to_datetime(events["date"], format="ISO8601")
    events["node_id"] = ox.distance.nearest_nodes(
        graph, X=events["longitude"].to_numpy(), Y=events["latitude"].to_numpy()
    )
    events.to_csv(
        destination(args.output),
        columns=["node_id", "date", "primary_type", "latitude", "longitude"],
        index=False,
    )
    return dates.max().isoformat()


def main(argv=None):
    cli = parser(
        "Match crime locations to road nodes", PROCESSED / "node_crime_events.csv"
    )
    cli.add_argument(
        "--input", type=Path, default=RAW / "chicago_crime_2021_present.csv"
    )
    cli.add_argument("--graph", type=Path, default=GRAPH)
    run(cli, project, argv)


if __name__ == "__main__":
    main()
