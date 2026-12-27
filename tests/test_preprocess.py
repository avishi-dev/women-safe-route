"""Repeat the real offline workflow in independent directories with no source data downloads."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src import preprocess
from src.data.provenance import receipt, write_source
from src.features.artifacts import FEATURES
from src.training.inputs import load_graph


def run(snapshot, folder, *options):
    preprocess.main([*snapshot, "--output-dir", folder, *options])
    return json.loads((Path(folder) / "manifest.json").read_text())


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("mode", ["complaints", "degree"])
def test_repeated_snapshot_matches_at_every_stage(snapshot, mode):
    config = ["--lighting-mode", mode, "--seed", "7"]
    state = np.random.get_state(legacy=False)
    a = run(snapshot, "first", *config)
    np.random.default_rng(123).random(42)
    b = run(snapshot, "elsewhere/second", *config)
    assert a == b
    assert (
        Path("first/manifest.json").read_bytes()
        == Path("elsewhere/second/manifest.json").read_bytes()
    )
    assert a["schema_version"] == 1
    assert a["config"]["seed"] == (7 if mode == "degree" else None)
    assert a["config"]["crime_lookback_days"] == [30, 365]
    assert a["config"]["crime_reference"] == "2024-05-03T12:00:00"
    assert (a["config"]["complaint_reference"] is None) == (mode == "degree")
    assert a["graph"]["features"] == list(FEATURES)
    assert a["graph"]["node_key_type"] == "int64"
    assert a["versions"]["torch"] and a["versions"]["torch-geometric"]
    assert a["sources"]["crime"]["rows"] == 3
    assert set(a["sources"]["crime"]["schema"]) == set(pd.read_csv("raw.csv").columns)
    assert a["sources"]["crime"]["retrieved_at"] is None
    assert a["sources"]["crime"]["sha256"] == checksum(Path("raw.csv"))
    assert a["sources"]["graph"]["crs"] == "EPSG:4326"
    assert a["sources"]["graph"]["directed"]
    assert a["sources"]["graph"]["nodes"] == 6
    assert a["sources"]["graph"]["edges"] == 5
    assert ("lighting" in a["sources"]) == (mode == "complaints")

    outputs = a["artifacts"]
    assert set(outputs) == {
        "node_crime_events.csv",
        "node_camera_score.csv",
        "node_lighting.csv",
        "node_features.csv",
        "node_features_normalized.csv",
        "node_safety_score.csv",
        "graph_data.pt",
    }
    for folder in [Path("first"), Path("elsewhere/second")]:
        assert {path.name for path in folder.iterdir()} == {*outputs, "manifest.json"}
        for name, details in outputs.items():
            path = folder / name
            assert details["sha256"] == checksum(path)
            if name.endswith(".csv"):
                rows = pd.read_csv(path)
                assert details["rows"] == len(rows)
                assert set(details["schema"]) == set(rows.columns)
    graph = outputs["graph_data.pt"]
    assert (graph["nodes"], graph["edges"], graph["covered_nodes"]) == (6, 5, 2)
    assert graph["schema"]["x"] == {"dtype": "torch.float32", "shape": [6, 7]}
    assert graph["schema"]["edge_index"]["shape"] == [2, 5]
    first = load_graph(Path("first/graph_data.pt"))
    second = load_graph(Path("elsewhere/second/graph_data.pt"))
    for key, value in first.to_dict().items():
        assert torch.equal(value, second[key]), key
    assert np.array_equal(
        state["state"]["key"], np.random.get_state(legacy=False)["state"]["key"]
    )


def test_seed_changes_only_lighting_and_downstream_outputs(snapshot):
    def lighting(seed):
        return run(
            snapshot, str(seed), "--lighting-mode", "degree", "--seed", str(seed)
        )["artifacts"]

    a, b = lighting(7), lighting(11)
    assert a["node_lighting.csv"]["sha256"] != b["node_lighting.csv"]["sha256"]
    for name in (
        "node_camera_score.csv",
        "node_features.csv",
        "node_features_normalized.csv",
    ):
        assert a[name] == b[name]


def test_receipt_time_is_the_only_difference_for_identical_retrievals(snapshot):
    source = Path("raw.csv")
    write_source(
        source, kind="crime", url="https://example.org/events", query={"$limit": 3}
    )
    a = run(snapshot, "a")
    record = json.loads(receipt(source).read_text())
    record["retrieved_at"] = "2024-05-06T06:00:00+00:00"
    receipt(source).write_text(json.dumps(record))
    b = run(snapshot, "b")
    assert (
        a["sources"]["crime"]["retrieved_at"] != b["sources"]["crime"]["retrieved_at"]
    )
    assert a["sources"]["crime"]["query"] == {"$limit": 3}
    a["sources"]["crime"].pop("retrieved_at")
    b["sources"]["crime"].pop("retrieved_at")
    assert a == b


def test_changed_source_aborts_without_publishing(snapshot, capsys):
    path = Path("raw.csv")
    write_source(path, kind="crime", url="https://example.org/events", query={})
    path.write_text(path.read_text() + "\n")
    with pytest.raises(SystemExit, match="2"):
        run(snapshot, "failed")
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert not Path("failed").exists()


def test_bad_late_input_leaves_no_partial_snapshot(snapshot, tmp_path, capsys):
    Path("lighting.csv").write_text("latitude,longitude\n41.8,-87.65\n")
    before = set(tmp_path.iterdir())
    with pytest.raises(SystemExit, match="2"):
        run(snapshot, "failed")
    assert "lighting.csv" in capsys.readouterr().err
    assert set(tmp_path.iterdir()) == before


def test_cannot_mix_or_replace_a_previous_build(snapshot, capsys):
    run(snapshot, "built")
    saved = Path("built/manifest.json").read_bytes()
    with pytest.raises(SystemExit, match="2"):
        run(snapshot, "built", "--lighting-mode", "degree")
    assert "already exists" in capsys.readouterr().err
    assert saved == Path("built/manifest.json").read_bytes()


def test_detect_input_replacement_during_run(snapshot, monkeypatch, capsys):
    build = preprocess.build

    def change_csv(args, directory):
        result = build(args, directory)
        args.cameras.write_text("latitude,longitude\n41.8,-87.3\n")
        return result

    monkeypatch.setattr(preprocess, "build", change_csv)
    with pytest.raises(SystemExit, match="2"):
        run(snapshot, "changed")
    assert "input changed" in capsys.readouterr().err
    assert not Path("changed").exists()


def test_lighting_draws_are_bound_to_ids_not_insertion_order(roads, tmp_path):
    import networkx as nx
    import osmnx as ox

    from src.features import build_lighting_features

    original = ox.load_graphml(roads)
    reversed_graph = nx.MultiDiGraph(**original.graph)
    reversed_graph.add_nodes_from(reversed(list(original.nodes(data=True))))
    for u, v, key, attrs in reversed(list(original.edges(keys=True, data=True))):
        reversed_graph.add_edge(u, v, key=key, **attrs)
    second = tmp_path / "other.graphml"
    ox.save_graphml(reversed_graph, second)
    for graph in (roads, second):
        build_lighting_features.main(
            [
                "--graph",
                str(graph),
                "--seed",
                "7",
                "--output",
                str(graph.with_suffix(".csv")),
            ]
        )
    assert (
        roads.with_suffix(".csv").read_bytes()
        == second.with_suffix(".csv").read_bytes()
    )
