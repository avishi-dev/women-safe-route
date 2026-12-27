"""Operational contracts shared by all public scripts."""

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULES = [
    ".".join(path.relative_to(ROOT).with_suffix("").parts)
    for path in sorted((ROOT / "src").rglob("*.py"))
]


def test_imports_are_inert_in_an_empty_checkout(tmp_path):
    # Start cold so pytest's collection order cannot conceal a cached import.
    script = """
import importlib, pathlib, sys

def guard(event, args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise AssertionError(f"network on import: {event}")
    if event == "open" and isinstance(args[0], str) and not pathlib.Path(args[0]).is_absolute():
        if args[0].startswith(("data/", "outputs/")):
            raise AssertionError(f"artifact access on import: {args[0]}")

sys.addaudithook(guard)
for name in sys.argv[1:]:
    importlib.import_module(name)
assert "matplotlib.pyplot" not in sys.modules, "plotting backend loaded on import"
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, *MODULES],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(ROOT),
            "MPLCONFIGDIR": str(tmp_path / "mpl"),
        },
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert list(tmp_path.iterdir()) == []


def test_commands_explain_their_outputs_without_running(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    commands = []
    for name in MODULES:
        mod = importlib.import_module(name)
        if hasattr(mod, "main"):
            commands.append(name)
            assert callable(getattr(mod, "main", None)), name
            with pytest.raises(SystemExit) as result:
                mod.main(["--help"])
            assert result.value.code == 0, name
            assert "--output-dir" in capsys.readouterr().out, name
    assert "src.preprocess" in commands
    assert len(commands) == 23
    assert list(tmp_path.iterdir()) == []


def test_missing_input_is_a_cli_error_without_artifacts(tmp_path):
    missing = tmp_path / "absent.graphml"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.features.build_node_cameras",
            "--graph",
            str(missing),
            "--output-dir",
            str(tmp_path / "out"),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 2
    assert str(missing) in result.stderr
    assert "Traceback" not in result.stderr
    assert not list(tmp_path.iterdir())


def test_refuse_input_overwrite(tmp_path):
    from src.features.build_features import main

    path = tmp_path / "node_crime_events.csv"
    original = "node_id,date\n12,2024-01-01\n"
    path.write_text(original)
    with pytest.raises(SystemExit, match="2"):
        main(["--directory", str(tmp_path), "--output", str(path)])
    assert path.read_text() == original
