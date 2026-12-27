"""Versioned, location-independent descriptions of offline preprocessing inputs and outputs."""

import json
import platform
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from src.data.provenance import describe_source, file_hash
from src.features.artifacts import FEATURES
from src.graph.locations import geographic_graph

PACKAGES = (
    "geopandas",
    "networkx",
    "numpy",
    "osmnx",
    "pandas",
    "pyproj",
    "scikit-learn",
    "scipy",
    "shapely",
    "torch",
    "torch-geometric",
)


def table_schema(path: Path) -> dict:
    """Count parsed records without keeping a second city-sized events table in memory."""
    columns: dict[str, set[str]] = {}
    count = 0
    for chunk in pd.read_csv(path, chunksize=50000):
        count += len(chunk)
        for field, dtype in chunk.dtypes.items():
            columns.setdefault(str(field), set()).add(str(dtype))
    return {
        "rows": count,
        "schema": {key: sorted(types) for key, types in columns.items()},
    }


def describe_inputs(paths: dict[str, Path]) -> dict:
    sources = {}
    for kind, path in paths.items():
        source = describe_source(kind, path)
        if kind == "graph":
            graph = geographic_graph(path)
            source.update(
                {
                    "nodes": len(graph),
                    "edges": graph.number_of_edges(),
                    "crs": "EPSG:4326",
                    "directed": graph.is_directed(),
                    "node_key_type": "int64",
                    "schema": {
                        "nodes": sorted(
                            {name for _, row in graph.nodes(data=True) for name in row}
                        ),
                        "edges": sorted(
                            {
                                name
                                for _, _, row in graph.edges(data=True)
                                for name in row
                            }
                        ),
                    },
                }
            )
        else:
            source.update(table_schema(path))
        sources[kind] = source
    return sources


def graph_schema(data) -> dict:
    return {
        "nodes": int(data.num_nodes),
        "edges": int(data.num_edges),
        "covered_nodes": int(data.coverage_mask.sum()),
        "schema": {
            name: {"dtype": str(tensor.dtype), "shape": list(tensor.shape)}
            for name, tensor in data.to_dict().items()
        },
    }


def write_manifest(folder: Path, sources: dict, config: dict, graph) -> None:
    artifacts = {}
    for path in sorted(folder.iterdir()):
        details = (
            graph_schema(graph) if path.name == "graph_data.pt" else table_schema(path)
        )
        artifacts[path.name] = {**details, "sha256": file_hash(path)}

    manifest = {
        "schema_version": 1,
        "pipeline_version": 1,
        "sources": sources,
        "config": config,
        "versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in PACKAGES},
        },
        "graph": {
            "crs": sources["graph"]["crs"],
            "node_order": "ascending numeric OSM node_id",
            "node_key_type": "int64",
            "features": list(FEATURES),
            "label": "safety_score (hand-weighted proxy)",
            "coverage": "coverage_mask marks nodes with recorded events",
        },
        "artifacts": artifacts,
    }
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
