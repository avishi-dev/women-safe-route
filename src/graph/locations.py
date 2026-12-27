"""Read spatial inputs for stages that consume geographic coordinates."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.cli import require_file
from src.features.artifacts import read_graph


def geographic_graph(path: Path):
    from pyproj import CRS

    graph = read_graph(path)
    if (
        not graph.graph.get("crs")
        or CRS.from_user_input(graph.graph["crs"]).to_epsg() != 4326
    ):
        raise ValueError(
            f"{path}: expected EPSG:4326 road network (longitude, latitude)"
        )
    for node, attrs in graph.nodes(data=True):
        if (
            "x" not in attrs
            or "y" not in attrs
            or not (-180 <= attrs["x"] <= 180 and -90 <= attrs["y"] <= 90)
        ):
            raise ValueError(f"{path}: invalid longitude/latitude for node {node}")
    return graph


def locations(path: Path, fields: tuple[str, ...] = ()) -> pd.DataFrame:
    rows = pd.read_csv(require_file(path))
    missing = {"latitude", "longitude", *fields}.difference(rows.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    rows = rows.dropna(subset=["latitude", "longitude"]).copy()
    if rows.empty:
        raise ValueError(f"{path}: no geocoded rows")
    for column, bound in (("latitude", 90), ("longitude", 180)):
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
        if not rows[column].between(-bound, bound).all():
            raise ValueError(f"{path}: invalid {column}, expected [-{bound}, {bound}]")
    return rows


def weighted_neighbors(graph, rows, radius, spread):
    """Retain the prototype's Gaussian distance approximation in WGS84 degrees."""
    from scipy.spatial import KDTree

    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("--radius-degrees must be finite and positive")
    coords = np.array([(attrs["y"], attrs["x"]) for _, attrs in graph.nodes(data=True)])
    tree = KDTree(coords)
    for point in rows[["latitude", "longitude"]].to_numpy():
        indices = tree.query_ball_point(point, r=radius)
        distances = np.linalg.norm(coords[indices] - point, axis=1)
        yield indices, np.exp(-0.5 * (distances / (radius * spread)) ** 2)
