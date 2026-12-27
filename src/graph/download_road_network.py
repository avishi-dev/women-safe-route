import time
from contextlib import contextmanager

from src.cli import GRAPH, destination, parser, positive, run
from src.data.provenance import write_source


@contextmanager
def request_limits(settings, timeout):
    """Keep OSMnx from recursively retrying a rate-limited request indefinitely."""

    def check_status(response, **kwargs):
        response.raise_for_status()

    options = {
        "use_cache": False,
        "requests_timeout": timeout,
        "requests_kwargs": {"verify": True, "hooks": {"response": check_status}},
    }
    previous = {name: getattr(settings, name) for name in options}
    try:
        for name, value in options.items():
            setattr(settings, name, value)
        yield
    finally:
        for name, value in previous.items():
            setattr(settings, name, value)


def download(args):
    import osmnx as ox
    import requests

    if args.output.suffix.lower() != ".graphml":
        raise ValueError("--output must be a .graphml file")
    if not args.city.strip():
        raise ValueError("--city cannot be blank")
    graph = None
    with request_limits(ox.settings, args.timeout):
        for attempt in range(3):
            try:
                graph = ox.graph_from_place(
                    args.city, network_type=args.network_type, simplify=True
                )
                break
            except requests.RequestException as exc:
                status = exc.response.status_code if exc.response is not None else None
                if (
                    isinstance(exc, requests.exceptions.SSLError)
                    or (
                        status is not None
                        and status not in (408, 429, 500, 502, 503, 504)
                    )
                    or attempt == 2
                ):
                    raise RuntimeError(
                        f"Could not retrieve roads for {args.city}: {exc}"
                    ) from exc
                time.sleep(2**attempt)
        if not graph or not graph.is_directed() or not graph.graph.get("crs"):
            raise ValueError("Expected a directed road graph with a CRS")
        ox.save_graphml(graph, destination(args.output))
        if args.record_source:
            write_source(
                args.output,
                kind="graph",
                url=ox.settings.overpass_url,
                query={
                    "city": args.city,
                    "network_type": args.network_type,
                    "simplify": True,
                    "geocoder": ox.settings.nominatim_url,
                },
            )


def main(argv=None):
    cli = parser("Download a road network from OpenStreetMap", GRAPH)
    cli.add_argument(
        "--record-source",
        action="store_true",
        help="Write a hash-bound .source.json beside the GraphML",
    )
    cli.add_argument("--city", default="Chicago, Illinois, USA")
    cli.add_argument(
        "--network-type", choices=("drive", "walk", "bike", "all"), default="drive"
    )
    cli.add_argument("--timeout", type=positive, default=180)
    run(cli, download, argv)


if __name__ == "__main__":
    main()
