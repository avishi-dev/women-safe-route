"""Check that downloader receipts reach the manifest with the actual effective query."""

import json
from unittest.mock import Mock

import osmnx as ox
import pytest

from src.data import download_cameras, download_chicago_crime, download_lighting, portal
from src.data.provenance import describe_source, receipt
from src.graph import download_road_network


@pytest.mark.parametrize(
    ("command", "kind"),
    [
        (download_chicago_crime, "crime"),
        (download_lighting, "lighting"),
        (download_cameras, "cameras"),
    ],
)
def test_portal_receipt_excludes_row_values_and_binds_csv(
    command, kind, monkeypatch, tmp_path
):
    # Create one valid row for every selected field without using network access.
    row = dict.fromkeys(portal.FIELDS[kind], "sample-only")
    row.update(latitude="41.8", longitude="-87.6")
    if kind in portal.DATES:
        row[portal.DATES[kind]] = "2024-06-01T12:00:00"
    if kind == "lighting":
        row["sr_type"] = portal.TYPES[0]
    fetch = Mock(return_value=[row])
    monkeypatch.setattr(portal, "fetch_page", fetch)
    path = tmp_path / "snapshot.csv"
    flags = ["--output", str(path), "--record-source", "--page-size", "20"]
    if kind in portal.DATES:
        flags += ["--start", "2024-05-01", "--end", "2024-07-01"]
    command.main(flags)
    record = describe_source(kind, path)
    assert record["url"] == command.URL
    assert record["query"]["$limit"] == 20
    assert "$offset" not in record["query"]
    if kind in portal.DATES:
        assert "2024-05-01" in record["query"]["$where"]
        assert "2024-07-01" in record["query"]["$where"]
    assert record["retrieved_at"].endswith("+00:00")
    assert "sample-only" not in receipt(path).read_text()


def test_road_receipt_records_actual_place_and_network(roads, tmp_path, monkeypatch):
    graph = ox.load_graphml(roads)
    monkeypatch.setattr(ox, "graph_from_place", Mock(return_value=graph))
    target = tmp_path / "copy.graphml"
    download_road_network.main(
        [
            "--city",
            "Synthetic grid",
            "--network-type",
            "walk",
            "--output",
            str(target),
            "--record-source",
        ]
    )
    record = describe_source("graph", target)
    assert record["url"] == ox.settings.overpass_url
    assert record["query"]["city"] == "Synthetic grid"
    assert record["query"]["network_type"] == "walk"
    assert record["query"]["simplify"] is True
    assert record["query"]["geocoder"] == ox.settings.nominatim_url


def test_invalid_receipt_fails_with_filename(tmp_path):
    data = tmp_path / "local.csv"
    data.write_text("node_id\\n1\\n")
    receipt(data).write_text(json.dumps({"kind": "lighting"}))
    with pytest.raises(ValueError, match="local.csv.source.json.*crime"):
        describe_source("crime", data)
