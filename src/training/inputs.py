"""CPU-first readers for local graph tensors and checkpoints."""

from pathlib import Path
from pickle import UnpicklingError

import torch

from src.cli import PROCESSED, parser, require_file
from src.features.artifacts import FEATURES


def graph_parser(description, output):
    cli = parser(description, output)
    cli.add_argument("--graph", type=Path, default=PROCESSED / "graph_data.pt")
    return cli


def load_weights(path: Path):
    try:
        return torch.load(require_file(path), map_location="cpu", weights_only=True)
    except (
        UnpicklingError,
        EOFError,
        RuntimeError,
        IndexError,
        ValueError,
        AttributeError,
    ) as exc:
        raise ValueError(f"{path}: invalid or incompatible tensor artifact") from exc


def load_graph(path: Path):
    from torch_geometric.data import Data
    from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
    from torch_geometric.data.storage import GlobalStorage

    with torch.serialization.safe_globals(
        [Data, DataEdgeAttr, DataTensorAttr, GlobalStorage]
    ):
        graph = load_weights(path)
    if not isinstance(graph, Data):
        raise ValueError(f"{path}: expected a PyG Data graph")
    if (
        not isinstance(graph.x, torch.Tensor)
        or graph.x.ndim != 2
        or (
            not len(graph.x)
            or graph.x.shape[1] != len(FEATURES)
            or graph.x.dtype != torch.float32
            or not torch.isfinite(graph.x).all()
        )
    ):
        raise ValueError(
            f"{path}: expected non-empty finite float32 features with {len(FEATURES)} columns"
        )
    if (
        not isinstance(graph.edge_index, torch.Tensor)
        or graph.edge_index.dtype != torch.long
    ):
        raise ValueError(f"{path}: expected int64 edge_index")
    try:
        graph.validate(raise_on_error=True)
    except ValueError as exc:
        raise ValueError(f"{path}: invalid graph structure: {exc}") from exc
    return graph


def ratio(value: str) -> float:
    number = float(value)
    if not 0 < number <= 1:
        raise ValueError("expected a ratio in (0, 1]")
    return number
