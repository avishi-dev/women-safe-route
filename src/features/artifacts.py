"""Shared CSV contracts for the Chicago road graph."""

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

PROCESSED = Path("data/processed")
GRAPH = Path("data/graphs/chicago_drive.graphml")
FEATURES = (
    "total_crimes",
    "night_crimes",
    "day_crimes",
    "weekday_crimes",
    "weekend_crimes",
    "recent_30_days",
    "recent_365_days",
)


def read_graph(path: Path) -> nx.MultiDiGraph:
    if not path.is_file():
        raise FileNotFoundError(f"Missing input: {path}")
    import osmnx as ox

    graph = ox.load_graphml(path)
    if not graph or not graph.is_directed():
        raise ValueError(f"{path}: expected a non-empty directed road graph")
    return graph


def read_rows(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    """Read node keys without a floating-point round trip, including large OSM IDs."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing input: {path}")
    try:
        rows = pd.read_csv(path, dtype={"node_id": "string"})
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"{path}: empty CSV") from exc

    if not isinstance(rows.index, pd.RangeIndex):
        raise ValueError(f"{path}: rows contain more fields than the header")
    missing = {"node_id", *columns}.difference(rows.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if rows.empty:
        raise ValueError(f"{path}: no rows")
    ids = rows["node_id"]
    if not ids.str.fullmatch(r"-?[0-9]+", na=False).all():
        raise ValueError(f"{path}: node_id must contain integer keys")
    try:
        rows["node_id"] = ids.to_numpy(dtype=str).astype("int64")
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{path}: node_id must fit signed int64") from exc
    return rows.set_index("node_id").loc[:, list(columns)]


def read_nodes(
    path: Path, columns: tuple[str, ...], *, score: bool = False
) -> pd.DataFrame:
    rows = read_rows(path, columns)
    if not rows.index.is_unique:
        raise ValueError(f"{path}: duplicate node_id")
    for name, values in rows.items():
        if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            raise ValueError(f"{path}: {name} must contain finite numbers")
        if score and not values.between(0, 1).all():
            raise ValueError(f"{path}: {name} must be in [0, 1]")
    return rows


def check_coverage(path: Path, actual: pd.Index, expected: pd.Index) -> None:
    missing = expected.difference(actual)
    extra = actual.difference(expected)
    if len(missing) or len(extra):
        raise ValueError(
            f"{path}: node_id coverage mismatch, "
            f"missing {len(missing)} {missing[:3].tolist()}, "
            f"unexpected {len(extra)} {extra[:3].tolist()}"
        )


def read_counts(directory: Path) -> pd.DataFrame:
    path = directory / "node_features.csv"
    counts = read_nodes(path, FEATURES)
    values = counts.to_numpy()
    if (values < 0).any() or (values % 1 != 0).any():
        raise ValueError(f"{path}: expected non-negative integer crime counts")
    total = counts["total_crimes"]
    if not (
        (total > 0)
        & (counts["night_crimes"] + counts["day_crimes"] == total)
        & (counts["weekday_crimes"] + counts["weekend_crimes"] == total)
        & (counts["recent_30_days"] <= counts["recent_365_days"])
        & (counts["recent_365_days"] <= total)
    ).all():
        raise ValueError(f"{path}: inconsistent crime counts")
    return counts
