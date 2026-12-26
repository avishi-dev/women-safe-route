# Current Progress

Integration status: P0.1 awaits review and integration into main.

## 2026-12-26 — P0.1 dependency and test baseline

- Pinned direct dependencies including SciPy and UMAP. Removed unused Folium.
  Documented CPU setup, current artifacts and the seven-feature reconstruction task.
- Configured pytest discovery under `tests/`. Replaced the three
  artifact-dependent print scripts under `src/training/test_*.py` with assertions
  in `tests/` using the current GraphAutoEncoder and mask_nodes APIs.
- Installed requirements into an empty CPython 3.14.2 venv on Apple Silicon
  macOS 26.2 using cached wheels with pip --no-index --find-links because
  PyPI DNS failed. PyTorch 2.10.0 and PyG 2.8.0 ran on CPU.
  `python -m pip check` passed and all 15 direct dependencies imported.
  `python -m pytest -q` passed 3 tests with 38 dependency deprecation warnings
  from TorchScript and PyG typing. `python -m compileall -q src tests` passed.
- After integration, P0.2 is next. Reconcile crime aggregates, index and labels against a fixture
  graph with explicit ordering and coverage. Empty masks remain a P1.6 issue.

## Open baseline limitations

- The model reconstructs crime features. The hand-weighted index is a proxy.
- The index script expects `node_crime_counts.csv`, and its output differs from
  the graph builder's expected `node_labels.csv`. The graph builder uses a
  default label of 1.0 where crime features are missing.
- The smoke suite uses a tiny synthetic graph. It exercises the model and
  masking helpers only. Several data scripts run at import time.
