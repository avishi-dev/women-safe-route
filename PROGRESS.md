# Current Progress

P0.1 merged into `main` in PR #2. P0.2 is ready for review on
`fix/graph-artifact-contracts`.

## 2026-12-27 — P0.4 deterministic preprocessing artifact

`feat/preprocessing-manifest` is under review on top of PR #4
(`fix/safe-script-entrypoints`). PRs #3 and #4 were open at branch creation.
Check the comparison and retarget this branch to main after #4 integrates.

- Added `python -m src.preprocess --output-dir outputs/snapshot-a` for
  offline raw inputs. The snapshot includes six CSVs, a PyG graph and a
  versioned manifest. Downloaders can bind a query and UTC retrieval time
  to their output with `--record-source`. Unknown acquisition fields remain null.
- Rebuilt one six-node offline fixture twice per lighting mode in separate
  Python processes. Changing the Python hash seed while holding the pipeline
  seed fixed yielded equal manifests and all seven file hashes in each pair.
  Changing the degree proxy seed changes the lighting CSV. Input changes
  during a build, stale receipts and malformed complaints fail before publication.
- `python -m pytest -q` passed all 79 tests with 134 PyTorch and PyG
  deprecation warnings. The 14 preprocessing and receipt cases use local
  inputs and mocked acquisition. Ruff lint and formatting on the 15 Python
  files, Pyright on `src tests`, compileall, pip check and diff checks passed.
  No live API or production-scale reproducibility check was performed.
- Next is P1.5. Lock the reconstruction feature and target contract and specify
  the baseline and leakage risks before measuring model quality.

## 2026-12-27 — P0.3 script entry points

Review branch `fix/safe-script-entrypoints` starts at PR #3's
`fix/graph-artifact-contracts` tip. This keeps the entry point changes
reviewable while #3 is open. Retarget this PR to `main` after #3 integrates.

- All 22 commands expose `main(argv)`, `--help`, explicit destinations and
  error exits. Importing the 38 source files in a fresh process left the
  empty working directory untouched and passed the socket and plotting guards.
- Portal tests used mocked responses for verified TLS, HTTP handling, timeouts,
  retries, date windows, pagination and failure on a malformed later page.
  The OSMnx fixture verifies settings restoration and a bounded retry path.
  Live service availability and current portal contents remain unverified.
- `python -m pytest -q` passed 65 tests with 134 dependency deprecation warnings.
  The local six-node fixture exercises the script parsers through a one-epoch
  CPU checkpoint and embedding round-trip, checking the exact output set.
  This exercises file handling only. Model evaluation remains out of scope.
- `python -m pip check`, `python -m compileall -q src tests`, Pyright on
  `src tests`, changed-file Ruff checks and `git diff --check` passed.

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
- A local snapshot can lack retrieval records. Equal node sets cannot prove temporal alignment.
