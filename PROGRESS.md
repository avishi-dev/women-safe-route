# Current Progress

P0.1 merged into `main` in PR #2. P0.2 is ready for review on
`fix/graph-artifact-contracts`.

## 2026-12-26 — P0.2 graph artifact contracts

- Rebuilt the offline path from projected events to `graph_data.pt`. The
  standardized features and proxy scores now use the same observed node set.
  The graph retains event-free nodes with a coverage mask. Rebuild embeddings
  before plotting because graph tensor rows now follow numeric OSM ID order.
- `python -m pytest -q` passed 25 tests, including 22 graph contract tests.
  The synthetic GraphML fixture covers a parallel road, reverse direction,
  an isolated node, shuffled rows, malformed inputs and CPU reconstruction.
- All four README module commands ran in a temporary directory against existing
  local inputs. The result had 29,703 nodes, 77,645 directed edges, 27,419 nodes
  with recorded events and 2,284 without. These counts describe one local
  snapshot. Data retrieval and model quality were outside this check.
- Next is P0.3, starting with the remaining import-time side effects and the
  camera downloader's TLS bypass. Snapshot manifests belong to P0.4.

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

## Open limitations

- The model reconstructs crime features. The hand-weighted index is a proxy.
- The current training loop samples across the entire graph. It does not
  distinguish uncovered placeholders during reconstruction, and an empty
  random mask can produce a non-finite loss. Training fixes remain in P1.6.
- Several upstream data scripts still run on import. The local inputs lack
  a shared snapshot identifier, so matching keys alone cannot verify dates.
