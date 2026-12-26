from pathlib import Path

import pandas as pd
import torch
from torch_geometric.data import Data

from src.features.artifacts import (
    FEATURES,
    GRAPH,
    PROCESSED,
    check_coverage,
    read_counts,
    read_graph,
    read_nodes,
)


def build_graph(graph_path: Path = GRAPH, directory: Path = PROCESSED) -> Data:
    graph = read_graph(graph_path)
    node_ids = pd.Index(sorted(graph.nodes), name="node_id", dtype="int64")
    feature_path = directory / "node_features_normalized.csv"
    score_path = directory / "node_safety_score.csv"
    features = read_nodes(feature_path, FEATURES)
    scores = read_nodes(score_path, ("safety_score",), score=True)
    unknown = features.index.difference(node_ids)
    if len(unknown):
        raise ValueError(f"{feature_path}: node_id {unknown[0]} outside graph")
    # Two truncated outputs can agree with each other and still lose observations.
    observed = read_counts(directory).index
    check_coverage(feature_path, features.index, observed)
    check_coverage(score_path, scores.index, observed)

    # Join by OSM ID before converting to dense, zero-based PyG indices.
    positions = {node: i for i, node in enumerate(node_ids)}
    edges = sorted(
        (positions[u], positions[v], key) for u, v, key in graph.edges(keys=True)
    )
    edge_rows = torch.tensor(edges, dtype=torch.long).reshape(-1, 3)

    x = torch.tensor(
        features.reindex(node_ids, fill_value=0).values, dtype=torch.float32
    )
    if not torch.isfinite(x).all():
        raise ValueError(f"{feature_path}: features must fit finite float32 values")
    data = Data(
        x=x,
        y=torch.tensor(
            scores.reindex(node_ids, fill_value=0).values, dtype=torch.float32
        ),
        node_id=torch.tensor(node_ids.values, dtype=torch.long),
        coverage_mask=torch.tensor(node_ids.isin(features.index)),
        edge_index=edge_rows[:, :2].t().contiguous(),
        edge_key=edge_rows[:, 2].contiguous(),
    )
    data.validate(raise_on_error=True)
    torch.save(data, directory / "graph_data.pt")
    return data


if __name__ == "__main__":
    print(build_graph())
