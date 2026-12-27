"""Use the command parsers with small, offline inputs and isolated outputs."""

import importlib
from pathlib import Path

import networkx as nx
import osmnx as ox
import pandas as pd
import pytest
import torch

from src.data import portal


@pytest.fixture
def roads(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph = nx.MultiDiGraph(crs="EPSG:4326")
    for node in range(6):
        graph.add_node(node, x=-87.65 + node * 0.001, y=41.8 + (node % 2) * 0.001)
        if node:
            graph.add_edge(node - 1, node, length=125.0)
    path = tmp_path / "roads.graphml"
    ox.save_graphml(graph, path)
    return path


def files(directory):
    return {
        file.relative_to(directory) for file in directory.rglob("*") if file.is_file()
    }


def test_offline_commands_write_exactly_the_declared_artifacts(roads, tmp_path):
    from src.features import build_features, build_safety_score, normalize_features
    from src.graph import build_pyg_graph
    from src.training import create_masks, extract_embeddings, train_autoencoder

    (tmp_path / "raw.csv").write_text(
        "date,primary_type,latitude,longitude\n"
        "2024-05-01T19:00:00,fixture,41.8,-87.65\n"
        "2024-05-02T10:00:00,fixture,41.8,-87.648\n"
        "2024-05-03T12:00:00,fixture,41.8,-87.648\n"
    )
    (tmp_path / "lighting.csv").write_text(
        "sr_type,created_date,status,latitude,longitude\n"
        f"{portal.TYPES[0]},2024-05-03,Open,41.8,-87.65\n"
    )
    (tmp_path / "cameras.csv").write_text("latitude,longitude\n41.8,-87.65\n")
    graph_args = ["--graph", str(roads)]
    outputs = tmp_path / "derived"
    expected = files(tmp_path)

    def stage(module, filename, *flags):
        module.main([*flags, "--output-dir", str(outputs)])
        result = outputs / filename
        expected.add(result.relative_to(tmp_path))
        assert files(tmp_path) == expected, module.__name__
        assert result.stat().st_size
        return result

    from src.features import build_node_cameras, build_node_lighting
    from src.graph import project_crimes_to_nodes

    stage(
        project_crimes_to_nodes,
        "node_crime_events.csv",
        *graph_args,
        "--input",
        "raw.csv",
    )
    stage(
        build_node_cameras,
        "node_camera_score.csv",
        *graph_args,
        "--input",
        "cameras.csv",
    )
    lighting = stage(
        build_node_lighting, "node_lighting.csv", *graph_args, "--input", "lighting.csv"
    )
    assert pd.read_csv(lighting)["lighting_score"].min() == pytest.approx(0.88)

    folder = ["--directory", str(outputs)]
    stage(build_features, "node_features.csv", *folder)
    stage(normalize_features, "node_features_normalized.csv", *folder)
    stage(build_safety_score, "node_safety_score.csv", *graph_args, *folder)
    artifact = stage(build_pyg_graph, "graph_data.pt", *graph_args, *folder)

    model_args = ["--graph", str(artifact)]
    mask = stage(create_masks, "masks.pt", *model_args, "--seed", "7")
    assert torch.load(mask, weights_only=True).shape == (6, 7)
    checkpoint = stage(
        train_autoencoder,
        "best_graph_autoencoder.pt",
        *model_args,
        "--device",
        "cpu",
        "--epochs",
        "1",
        "--mask-ratio",
        "1",
        "--seed",
        "7",
    )
    saved = stage(
        extract_embeddings,
        "node_embeddings.pt",
        *model_args,
        "--checkpoint",
        str(checkpoint),
    )
    assert torch.load(saved, weights_only=True).shape == (6, 64)


def test_seeded_lighting_does_not_touch_global_rng(roads, tmp_path):
    import numpy as np

    from src.features import build_lighting_features

    state = np.random.get_state(legacy=False)
    for name in ("a.csv", "b.csv"):
        build_lighting_features.main(
            ["--graph", str(roads), "--seed", "7", "--output", name]
        )
    assert Path("a.csv").read_bytes() == Path("b.csv").read_bytes()
    current = np.random.get_state(legacy=False)
    assert np.array_equal(current["state"]["key"], state["state"]["key"])
    assert files(tmp_path) == {Path("a.csv"), Path("b.csv"), Path("roads.graphml")}


def test_invalid_coordinates_leave_no_artifacts(roads, capsys):
    from src.features import build_node_cameras

    Path("bad.csv").write_text("latitude,longitude\n91,1\n")
    with pytest.raises(SystemExit, match="2"):
        build_node_cameras.main(
            ["--input", "bad.csv", "--graph", str(roads), "--output", "bad-output.csv"]
        )
    assert "latitude" in capsys.readouterr().err
    assert not Path("bad-output.csv").exists()


def test_invalid_tensor_artifact_is_actionable(roads, capsys):
    from src.training import create_masks

    Path("invalid.pt").write_bytes(b"invalid")
    with pytest.raises(SystemExit, match="2"):
        create_masks.main(["--graph", "invalid.pt"])
    assert "invalid.pt" in capsys.readouterr().err
    assert not Path("data").exists()


@pytest.mark.parametrize("module", ["plot_road_network", "show_graph"])
def test_plot_is_headless_and_writes_one_file(roads, tmp_path, monkeypatch, module):
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: pytest.fail("unexpected display"))
    command = importlib.import_module(f"src.visualization.{module}")
    command.main(["--graph", str(roads), "--output", "figs/example.png", "--dpi", "36"])
    assert files(tmp_path) == {Path("roads.graphml"), Path("figs/example.png")}
    assert Path("figs/example.png").read_bytes().startswith(b"\x89PNG")
    assert not plt.get_fignums()


@pytest.mark.parametrize(
    ("module", "column", "value"),
    [
        ("camera_heatmap", "camera_score", 0.4),
        ("crime_heatmap", "total_crimes", 1),
        ("lighting_heatmap", "lighting_score", 0.7),
        ("safety_map", "safety_score", 0.8),
    ],
)
def test_score_maps_read_selected_graph_and_csv(roads, tmp_path, module, column, value):
    path = tmp_path / "values.csv"
    pd.DataFrame({"node_id": list(reversed(range(6))), column: [value] * 6}).to_csv(
        path, index=False
    )
    command = importlib.import_module(f"src.visualization.{module}")
    command.main(
        [
            "--graph",
            str(roads),
            "--input",
            str(path),
            "--output",
            "out.png",
            "--dpi",
            "18",
        ]
    )
    assert files(tmp_path) == {
        Path("roads.graphml"),
        Path("values.csv"),
        Path("out.png"),
    }


def test_alternate_crs_is_rejected_before_projection(roads, capsys):
    from src.features import build_node_cameras

    graph = ox.load_graphml(roads)
    graph.graph["crs"] = "EPSG:3857"
    ox.save_graphml(graph, roads)
    with pytest.raises(SystemExit, match="2"):
        build_node_cameras.main(["--graph", str(roads), "--output", "invalid.csv"])
    assert "EPSG:4326" in capsys.readouterr().err
    assert not Path("invalid.csv").exists()


def test_mismatched_embeddings_fail_before_umap(roads, tmp_path, capsys):
    from src.visualization import visualize_embeddings

    Path("counts.csv").write_text("node_id,total_crimes\n1,3\n")
    torch.save(torch.zeros(5, 64), "embeddings.pt")
    with pytest.raises(SystemExit, match="2"):
        visualize_embeddings.main(
            [
                "--graph",
                str(roads),
                "--input",
                "counts.csv",
                "--embeddings",
                "embeddings.pt",
                "--output",
                "unexpected.png",
            ]
        )
    assert "embeddings" in capsys.readouterr().err
    assert not Path("unexpected.png").exists()
