"""Network tests use only local responses and temporary destinations."""

import hashlib
import json
from unittest.mock import Mock

import pandas as pd
import pytest
import requests

from src.data import download_cameras, download_chicago_crime, download_lighting, portal
from src.graph import download_road_network


def response(rows, status=200):
    return Mock(status_code=status, json=Mock(return_value=rows))


CAMERA = {"latitude": "41.8", "longitude": "-87.6", "address": "Fixture"}
CRIME = {**CAMERA, "id": "1", "date": "2024-01-08T00:00:00", "primary_type": "Fixture"}


@pytest.fixture
def http(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    get = Mock()
    monkeypatch.setattr(portal.requests, "get", get)
    monkeypatch.setattr(portal.time, "sleep", Mock())
    return get


def test_crime_paging_and_date_window(http, tmp_path):
    http.side_effect = [
        response([CRIME]),
        response([{**CRIME, "id": "2"}]),
        response([]),
    ]
    target = tmp_path / "raw" / "events.csv"
    download_chicago_crime.main(
        [
            "--start",
            "2024-01-01",
            "--end",
            "2024-02-01",
            "--page-size",
            "1",
            "--max-pages",
            "3",
            "--output",
            str(target),
            "--timeout",
            "12",
        ]
    )
    assert pd.read_csv(target)["id"].tolist() == [1, 2]
    calls = [call.kwargs for call in http.call_args_list]
    assert [call["params"]["$offset"] for call in calls] == [0, 1, 2]
    assert all(call["timeout"] == 12 and call["verify"] for call in calls)
    assert "2024-02-01" in calls[0]["params"]["$where"]
    assert calls[0]["params"]["$order"] == "date ASC, id ASC"
    metadata = target.with_name("download_metadata.json")
    info = json.loads(metadata.read_text())
    assert info["records"] == 2
    assert info["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    assert set(target.parent.iterdir()) == {target, metadata}


@pytest.mark.parametrize(
    "command", [download_lighting, download_cameras, download_chicago_crime]
)
def test_transient_errors_retry_then_save_verified_response(command, http, tmp_path):
    row = {
        **CRIME,
        "status": "open",
        "sr_type": portal.TYPES[0],
        "created_date": "2024-01-01",
    }
    http.side_effect = [requests.Timeout(), response([], 429), response([row])]
    command.main(["--output-dir", str(tmp_path)])
    assert isinstance(portal.time.sleep, Mock)
    assert [call.args[0] for call in portal.time.sleep.call_args_list] == [1, 2]
    assert all(
        call.kwargs["verify"] and call.args[0].startswith("https://")
        for call in http.call_args_list
    )
    assert len(list(tmp_path.glob("*.csv"))) == 1


@pytest.mark.parametrize(
    "bad",
    [
        response({"error": "server error"}),
        response([{"other": "column"}]),
        response([{**CAMERA, "latitude": "200"}]),
        response([None]),
        response([], 403),
        response([], 302),
        requests.exceptions.SSLError("bad certificate"),
        Mock(status_code=200, json=Mock(side_effect=ValueError("malformed"))),
    ],
)
def test_failed_later_page_preserves_previous_download(http, tmp_path, bad):
    path = tmp_path / "cameras.csv"
    path.write_text("previous snapshot")
    http.side_effect = [response([CAMERA]), bad]
    with pytest.raises(SystemExit, match="2"):
        download_cameras.main(["--output", str(path), "--page-size", "1"])
    assert http.call_count == 2
    assert path.read_text() == "previous snapshot"
    assert list(tmp_path.iterdir()) == [path]


def test_page_and_attempt_limits_fail_closed(http, tmp_path):
    http.return_value = response([CAMERA])
    with pytest.raises(SystemExit, match="2"):
        download_cameras.main(["--page-size", "1", "--max-pages", "2"])
    assert http.call_count == 2
    http.reset_mock()
    http.return_value = response([], 503)
    with pytest.raises(SystemExit, match="2"):
        download_cameras.main([])
    assert http.call_count == 3
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "flags",
    [
        ["--start", "bad"],
        ["--start", "2024-04-30", "--end", "2024-04-29"],
        ["--page-size", "0"],
        ["--max-pages", "-1"],
        ["--timeout", "0"],
    ],
)
def test_invalid_download_flags_fail_before_network(http, flags):
    with pytest.raises(SystemExit, match="2"):
        download_lighting.main(flags)
    http.assert_not_called()


def test_osm_retries_are_bounded_and_settings_restored(http, monkeypatch, tmp_path):
    import osmnx as ox

    previous = (
        ox.settings.requests_timeout,
        ox.settings.use_cache,
        ox.settings.requests_kwargs,
    )

    def unavailable(city, network_type, simplify):
        assert city == "Fixture" and network_type == "walk"
        assert ox.settings.requests_timeout == 10 and not ox.settings.use_cache
        options = ox.settings.requests_kwargs
        assert options["verify"] is True
        failure = requests.Response()
        failure.status_code = 504
        options["hooks"]["response"](failure)

    download = Mock(side_effect=unavailable)
    monkeypatch.setattr(ox, "graph_from_place", download)
    with pytest.raises(SystemExit, match="2"):
        download_road_network.main(
            ["--city", "Fixture", "--network-type", "walk", "--timeout", "10"]
        )
    assert download.call_count == 3
    assert previous == (
        ox.settings.requests_timeout,
        ox.settings.use_cache,
        ox.settings.requests_kwargs,
    )
    assert not list(tmp_path.iterdir())


def test_successful_osm_request_writes_only_the_explicit_graph(
    http, monkeypatch, tmp_path
):
    import networkx as nx
    import osmnx as ox

    graph = nx.MultiDiGraph(crs="EPSG:4326")
    graph.add_node(1, x=-87.6, y=41.8)
    graph.add_node(2, x=-87.61, y=41.81)
    graph.add_edge(1, 2, length=100)
    place = Mock(return_value=graph)
    monkeypatch.setattr(ox, "graph_from_place", place)
    download_road_network.main(
        ["--city", "Fixture City", "--output", "net/roads.graphml"]
    )
    place.assert_called_once_with("Fixture City", network_type="drive", simplify=True)
    result = tmp_path / "net/roads.graphml"
    assert list(result.parent.iterdir()) == [result]
    assert set(ox.load_graphml(result).nodes) == {1, 2}
    assert list(tmp_path.iterdir()) == [result.parent]


@pytest.mark.parametrize(
    "row",
    [
        {**CAMERA, "longitude": "invalid"},
        {**CAMERA, "latitude": None, "longitude": None},
        {**CAMERA, "longitude": -190},
        {**CAMERA, "latitude": "inf"},
    ],
)
def test_malformed_coordinates_never_reach_disk(http, tmp_path, row):
    http.return_value = response([row])
    with pytest.raises(SystemExit, match="2"):
        download_cameras.main(["--output", "bad.csv"])
    assert not list(tmp_path.iterdir())
