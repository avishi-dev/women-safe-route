"""Build one versioned, local preprocessing snapshot for the graph autoencoder."""

import argparse
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree.ElementTree import ParseError

from networkx import NetworkXException

from src.cli import GRAPH, RAW, require_file
from src.data.provenance import file_hash
from src.features import (
    build_lighting_features,
    build_node_cameras,
    build_node_lighting,
)
from src.features.build_features import LOOKBACK_DAYS, build_features
from src.features.build_safety_score import build_safety_score
from src.features.normalize_features import normalize_features
from src.graph.build_pyg_graph import build_graph
from src.graph.project_crimes_to_nodes import project
from src.manifest import describe_inputs, write_manifest


def build(args, directory: Path):
    """Run the same seven stages as the individual offline commands."""
    crime_reference = project(
        argparse.Namespace(
            graph=args.graph,
            input=args.crime,
            output=directory / "node_crime_events.csv",
        )
    )
    build_node_cameras.build(
        argparse.Namespace(
            graph=args.graph,
            input=args.cameras,
            output=directory / "node_camera_score.csv",
            radius_degrees=args.camera_radius_degrees,
        )
    )
    lighting_path = directory / "node_lighting.csv"
    complaint_reference = None
    if args.lighting_mode == "degree":
        build_lighting_features.build(
            argparse.Namespace(graph=args.graph, output=lighting_path, seed=args.seed)
        )
    else:
        complaint_reference = build_node_lighting.build(
            argparse.Namespace(
                graph=args.graph,
                input=args.lighting,
                output=lighting_path,
                radius_degrees=args.lighting_radius_degrees,
            )
        )
    build_features(directory)
    normalize_features(directory)
    build_safety_score(directory, args.graph)
    graph = build_graph(args.graph, directory)
    return graph, crime_reference, complaint_reference


def preprocess(args):
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise ValueError(
            f"{output} already exists. Choose a new --output-dir for this snapshot"
        )
    paths = {"graph": args.graph, "crime": args.crime, "cameras": args.cameras}
    if args.lighting_mode == "complaints":
        paths["lighting"] = args.lighting
    for path in paths.values():
        require_file(path)
    if args.lighting_mode == "degree" and args.seed < 0:
        raise ValueError("--seed must be non-negative")
    sources = describe_inputs(paths)
    config = {
        "camera_radius_degrees": args.camera_radius_degrees,
        "lighting_mode": args.lighting_mode,
        "lighting_radius_degrees": args.lighting_radius_degrees
        if args.lighting_mode == "complaints"
        else None,
        "seed": args.seed if args.lighting_mode == "degree" else None,
        "crime_lookback_days": list(LOOKBACK_DAYS),
        "scaling": "StandardScaler over event-covered nodes",
    }
    # Readers see either a complete build with its manifest or no snapshot.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        directory = Path(tmp) / "snapshot"
        directory.mkdir()
        data, crime_reference, complaint_reference = build(args, directory)
        for kind, path in paths.items():
            if file_hash(path) != sources[kind]["sha256"]:
                raise ValueError(f"{path}: input changed while preprocessing")
        config.update(
            {
                "crime_reference": crime_reference,
                "complaint_reference": complaint_reference,
            }
        )
        write_manifest(directory, sources, config, data)
        directory.rename(output)
    logging.info("Saved %s", output / "manifest.json")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--graph", type=Path, default=GRAPH)
    cli.add_argument(
        "--crime", type=Path, default=RAW / "chicago_crime_2021_present.csv"
    )
    cli.add_argument("--cameras", type=Path, default=RAW / "chicago_cameras.csv")
    cli.add_argument("--lighting", type=Path, default=RAW / "chicago_lighting.csv")
    cli.add_argument(
        "--lighting-mode", choices=("complaints", "degree"), default="complaints"
    )
    cli.add_argument(
        "--camera-radius-degrees", type=float, default=build_node_cameras.DEFAULT_RADIUS
    )
    cli.add_argument(
        "--lighting-radius-degrees",
        type=float,
        default=build_node_lighting.DEFAULT_RADIUS,
    )
    cli.add_argument(
        "--seed",
        type=int,
        default=build_lighting_features.DEFAULT_SEED,
        help="Degree proxy only",
    )
    cli.add_argument(
        "--output-dir", type=Path, required=True, help="New snapshot directory"
    )
    args = cli.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        preprocess(args)
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        ParseError,
        NetworkXException,
    ) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
