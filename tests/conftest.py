"""Shared offline Chicago road fixture."""

import networkx as nx
import osmnx as ox
import pytest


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


@pytest.fixture
def snapshot(roads, tmp_path):
    from src.data import portal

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
    return [
        "--graph",
        str(roads),
        "--crime",
        "raw.csv",
        "--lighting",
        "lighting.csv",
        "--cameras",
        "cameras.csv",
    ]
