"""Exercise the production artifact stages offline with synthetic Chicago nodes."""

import networkx as nx
import osmnx as ox
import pandas as pd
import pytest
import torch

from src.features.artifacts import GRAPH, PROCESSED
from src.features.build_features import build_features
from src.features.build_safety_score import build_safety_score
from src.features.normalize_features import normalize_features
from src.graph.build_pyg_graph import build_graph
from src.models.gat import GraphAutoEncoder


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    GRAPH.parent.mkdir(parents=True)
    PROCESSED.mkdir(parents=True)
    graph = nx.MultiDiGraph(crs="EPSG:4326")
    for node in (30, 10, 20):
        graph.add_node(node, x=-87.6, y=41.8 + node / 1000)
    graph.add_edge(30, 10, key=0, length=10.0)
    graph.add_edge(30, 10, key=1, length=15.0)
    graph.add_edge(10, 30, key=0, length=12.0)
    ox.save_graphml(graph, GRAPH)

    (PROCESSED / "node_crime_events.csv").write_text(
        "node_id,date\n"
        "30,2024-01-06T18:00:00\n"
        "10,2024-01-08T06:00:00\n"
        "30,2022-01-02T04:00:00\n"
    )
    (PROCESSED / "node_lighting.csv").write_text(
        "node_id,lighting_score\n20,1\n30,0\n10,1\n"
    )
    (PROCESSED / "node_camera_score.csv").write_text(
        "node_id,camera_score\n10,0\n20,1\n30,1\n"
    )
    return PROCESSED


def test_events_to_saved_graph(inputs):
    counts = build_features()
    assert counts.columns.tolist() == [
        "total_crimes",
        "night_crimes",
        "day_crimes",
        "weekday_crimes",
        "weekend_crimes",
        "recent_30_days",
        "recent_365_days",
    ]
    assert counts.loc[30].tolist() == [2, 2, 0, 0, 2, 1, 1]
    assert counts.loc[10].tolist() == [1, 0, 1, 1, 0, 1, 1]
    normalize_features()
    scores = build_safety_score()
    assert scores.loc[30, "crime_count"] == 2
    # The joins must use IDs even when every CSV has a different row order.
    scores.iloc[::-1].to_csv(inputs / "node_safety_score.csv")
    build_graph()
    data = torch.load(inputs / "graph_data.pt", map_location="cpu", weights_only=False)
    assert data.node_id.tolist() == [10, 20, 30]
    assert data.coverage_mask.tolist() == [True, False, True]
    assert data.x.tolist() == [
        [-1, -1, 1, 1, -1, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [1, 1, -1, -1, 1, 0, 0],
    ]
    assert data.y.shape == (3, 1)
    assert data.y.flatten().tolist() == pytest.approx([0.83, 0.0, 0.555])
    assert data.num_edges == 3
    assert sorted(zip(*data.edge_index.tolist(), data.edge_key.tolist())) == [
        (0, 2, 0),
        (2, 0, 0),
        (2, 0, 1),
    ]
    with torch.inference_mode():
        prediction, _ = GraphAutoEncoder().eval()(data)
    assert prediction.shape == data.x.shape


def test_constant_counts_have_finite_scores_and_distinct_coverage(inputs):
    (inputs / "node_crime_events.csv").write_text("node_id,date\n30,2024-01-01\n")
    build_features()
    normalize_features()
    scores = build_safety_score()
    assert scores.loc[30, "crime_score"] == 0
    data = build_graph()
    assert data.coverage_mask.tolist() == [False, False, True]
    assert isinstance(data.x, torch.Tensor) and isinstance(data.y, torch.Tensor)
    assert torch.count_nonzero(data.x) == 0
    assert data.y[2].item() == pytest.approx(0.905)


@pytest.mark.parametrize(
    ("file", "content", "error"),
    [
        ("node_lighting.csv", "node_id,lighting_score\n10,1\n10,0\n", "duplicate"),
        ("node_camera_score.csv", "node_id,camera_score\n10,1\n", "coverage"),
        ("node_lighting.csv", "node_id,lighting_score\n10,1.1\n", "lighting_score"),
        ("node_camera_score.csv", "node_id,other\n10,1\n", "camera_score"),
        ("node_camera_score.csv", "node_id,camera_score\n10.5,1\n", "node_id"),
        ("node_camera_score.csv", "node_id,camera_score\n10,inf\n", "finite"),
    ],
)
def test_rejects_invalid_infrastructure(inputs, file, content, error):
    build_features()
    (inputs / file).write_text(content)
    with pytest.raises(ValueError, match=error):
        build_safety_score()
    assert not (inputs / "node_safety_score.csv").exists()


def test_rejects_missing_label_for_observed_node(inputs):
    build_features()
    normalize_features()
    (inputs / "node_safety_score.csv").write_text("node_id,safety_score\n10,0.2\n")
    with pytest.raises(ValueError, match="node_safety_score.csv.*missing 1.*30"):
        build_graph()
    assert not (inputs / "graph_data.pt").exists()


def test_rejects_nodes_outside_graph(inputs):
    (inputs / "node_crime_events.csv").write_text("node_id,date\n99,2024-01-01\n")
    build_features()
    normalize_features()
    (inputs / "node_safety_score.csv").write_text("node_id,safety_score\n99,0.2\n")
    with pytest.raises(ValueError, match="99 outside graph"):
        build_graph()


def test_missing_inputs_name_the_required_artifact(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="node_crime_events.csv"):
        build_features()
    with pytest.raises(FileNotFoundError, match="node_features.csv"):
        build_safety_score()
    with pytest.raises(FileNotFoundError, match="chicago_drive.graphml"):
        build_graph()


def test_infrastructure_must_cover_event_free_nodes_too(inputs):
    build_features()
    for filename in ("node_lighting.csv", "node_camera_score.csv"):
        path = inputs / filename
        rows = path.read_text().splitlines()
        path.write_text("\n".join(row for row in rows if not row.startswith("20,")))
    with pytest.raises(ValueError, match="node_lighting.csv.*missing 1.*20"):
        build_safety_score()


@pytest.mark.parametrize("bad_id", ["", "xyz", "10.0", "9223372036854775808"])
def test_invalid_event_ids_fail_before_aggregation(inputs, bad_id):
    (inputs / "node_crime_events.csv").write_text(
        f"node_id,date\n{bad_id},2024-01-01\n"
    )
    with pytest.raises(ValueError, match="node_crime_events.csv.*node_id"):
        build_features()


def test_feature_order_is_explicit_and_unknown_columns_are_excluded(inputs):
    counts = build_features()
    counts["safety_score"] = 0.9
    counts[counts.columns[::-1]].to_csv(inputs / "node_features.csv")
    normalized = normalize_features()
    assert normalized.columns.tolist() == counts.columns[:-1].tolist()


def test_invalid_date_is_actionable(inputs):
    (inputs / "node_crime_events.csv").write_text("node_id,date\n10,invalid\n")
    with pytest.raises(ValueError, match="node_crime_events.csv.*date"):
        build_features()


def test_matching_but_truncated_outputs_cannot_hide_recorded_events(inputs):
    build_features()
    normalize_features()
    build_safety_score()
    for filename in ("node_features_normalized.csv", "node_safety_score.csv"):
        path = inputs / filename
        pd.read_csv(path).iloc[:1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="node_features_normalized.csv.*missing 1.*30"):
        build_graph()


def test_missing_score_does_not_fall_back_to_legacy_labels(inputs):
    build_features()
    normalize_features()
    (inputs / "node_labels.csv").write_text("node_id,safety_score\n10,1\n30,1\n")
    with pytest.raises(FileNotFoundError, match="node_safety_score.csv"):
        build_graph()


def test_invalid_counts_fail_before_normalization(inputs):
    counts = build_features()
    counts.loc[30, "recent_30_days"] = 2
    counts.to_csv(inputs / "node_features.csv")
    with pytest.raises(ValueError, match="node_features.csv.*inconsistent"):
        normalize_features()


def test_non_finite_normalized_features_are_rejected(inputs):
    build_features()
    features = normalize_features()
    build_safety_score()
    features.loc[10, "night_crimes"] = float("nan")
    features.to_csv(inputs / "node_features_normalized.csv")
    with pytest.raises(ValueError, match="night_crimes.*finite"):
        build_graph()
