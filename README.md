# Women Safe Route

Women Safe Route is a Chicago road-network research prototype. Its graph attention
autoencoder reconstructs seven crime-derived features. Safety prediction and
route recommendation are future goals. The hand-weighted safety index is a
proxy for exploration.

## CPU setup and smoke tests

Run from the repository root with a standard CPython 3.14 installation.
The CPU smoke suite was verified with the following combination.

| Platform | Python | PyTorch | PyTorch Geometric | pytest |
| --- | --- | --- | --- | --- |
| macOS 26.2 on Apple Silicon, CPU | 3.14.2 | 2.10.0 | 2.8.0 | 8.4.2 |

```sh
python3.14 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
```

After installation the tests run offline. Pytest discovers tests under
`tests/`. A three-node in-memory graph exercises node masking, CPU inference,
reconstruction shape, embedding shape and finite loss at full masking.
The cold-import test discovers every Python file under `src/` and imports it
in a fresh process with network access blocked. An offline CLI fixture runs
projection, scoring, graph construction, one CPU training epoch and embedding
extraction. It checks the exact file list at each stage. Run these tests with
`python -m pytest -q tests/test_script_entrypoints.py tests/test_downloads.py tests/test_cli_pipeline.py`.

## Run individual stages

To aggregate a projected-event CSV and save the result to a separate folder, run

```sh
python -m src.features.build_features --directory data/processed --output-dir outputs/check
```

The command expects `node_crime_events.csv` in the input folder and writes
`outputs/check/node_features.csv`. For a complete offline run without existing
files, run `python -m pytest -q tests/test_cli_pipeline.py` instead.


Run `python -m src.preprocess --help` for the complete offline workflow or
`python -m src.<package>.<module> --help` for an individual stage. All 23
commands accept `--output-dir DIR`. The individual stages also accept
`--output PATH` for a full output filename, which takes precedence.
Invalid arguments or missing files return a non-zero status with a diagnostic
on stderr. Existing destinations can be replaced, so use a fresh directory
to keep a previous snapshot.

### Download a snapshot

These commands access external services. The Chicago portal feeds cover
Chicago even if you change the road network's `--city`. For other places,
supply matching local CSVs. The example requests a short date window.

```sh
python -m src.graph.download_road_network --city "Chicago, Illinois, USA" --network-type drive
python -m src.data.download_chicago_crime --start 2024-01-01 --end 2024-01-08
python -m src.data.download_lighting --start 2024-01-01 --end 2024-01-08
python -m src.data.download_cameras
```

Dates use inclusive starts and exclusive ends. Crime starts in 2021 by default
and lighting in 2024. Omitting the end date leaves the window open. Cameras
represent a location snapshot. Changing the dates keeps the historical default
filenames. The crime CSV also writes `download_metadata.json` beside it with
source, query, retrieval time, row count, columns and SHA-256.

Chicago CSV downloads verify TLS and request ordered JSON pages. Use
`--timeout` (30 seconds per request), `--page-size` (up to 50,000) and
`--max-pages` (100 by default). A full final page at the cap fails because
more rows may exist. Narrow the window or raise the cap. Rows are staged until
the last page succeeds. Transient errors get three attempts with one- and
two-second waits. Certificate errors stop immediately. The road command uses
OSMnx with a 180-second per-request timeout, up to three road download attempts,
and cache writes disabled.

### Prepare local inputs

Start with WGS84 GraphML (EPSG:4326) and the downloaded files under `data/raw/`.
Each command writes one CSV under `data/processed/`. Use `--graph` and `--input`
to change the GraphML and raw CSV paths.

```sh
python -m src.graph.project_crimes_to_nodes
python -m src.features.build_node_cameras
python -m src.features.build_node_lighting
```

The camera and complaint commands retain the exploratory degree-based
distance approximation. Their respective `--radius-degrees` defaults are
0.007 and 0.0006. A degree of longitude spans a shorter distance at Chicago's
latitude than a degree of latitude. These radii describe approximate
neighborhoods. The separate degree-based lighting experiment accepts
`--seed` and should use its own destination, for example
`python -m src.features.build_lighting_features --seed 42 --output outputs/experimental-lighting.csv`.

## Reproduce preprocessing offline

Run `python -m pytest -q tests/test_preprocess.py` for a repeatability check
without internet access or city-scale data. The test constructs a six-node
GraphML file and three synthetic CSVs. It compares every artifact from two
output directories, reloads the PyG tensors and checks the SHA-256 digests
independently.

### Build from existing files

`python -m src.preprocess` reads the road GraphML and the raw Chicago CSV
files from the download step. It performs no downloads. Use `--graph`,
`--crime`, `--lighting` and `--cameras` to override the local inputs.
The command stages the projection, camera and lighting scores, crime counts,
standardization, proxy and graph in a temporary sibling directory. It checks
the inputs again before publishing the result. Choose a new directory per run.
Existing snapshots are protected from accidental overwrites.

```sh
python -m src.preprocess --output-dir outputs/snapshot-a
python -m src.preprocess --output-dir outputs/snapshot-b
cmp outputs/snapshot-a/manifest.json outputs/snapshot-b/manifest.json
```

The individual commands below are useful when debugging intermediate files.

The default complaint-based lighting stage anchors time decay to the most recent
street light complaint. Its seed is `null` because the stage does not sample.
The separate `--lighting-mode degree --seed 42` experiment skips the lighting
CSV. A local NumPy generator assigns noise in sorted OSM node ID order.
This synthetic variation is an experimental assumption about lighting.
Use `--camera-radius-degrees` and `--lighting-radius-degrees` to change the
geographic approximations. The autoencoder still reconstructs the same seven crime counts.

### Read the manifest

The output directory holds six CSVs, `graph_data.pt` and `manifest.json`.
The files include projected event locations. Keep them outside Git and review
data sensitivity before sharing any snapshot.

| JSON section | What to check |
| --- | --- |
| `sources` | Hash of each input, parsed row counts, column types, GraphML schema and the available acquisition records |
| `config` | Lighting method, active seed and radii, event windows, reference dates and scaling policy |
| `versions` | Python and processing packages, including PyTorch, PyG, NumPy and the spatial stack |
| `graph` | CRS, integer OSM keys, node ordering, feature order, coverage and proxy semantics |
| `artifacts` | SHA-256 of each file, CSV row counts and inferred column types, graph node and edge counts, coverage, tensor dtypes and shapes |

Use `--record-source` on each of the four download commands above to save
`<filename>.source.json` beside its CSV or GraphML. Keep the receipt with the
matching file. The pipeline checks the dataset kind and content hash before
using the source URL, effective query and UTC retrieval time. For roads this
records the place, network type, simplification setting and service endpoints.
For portal data it records the select, filter, order and page size. Existing
local inputs without a receipt have `null` acquisition fields. The older
crime-only metadata file remains available for compatibility.

Compare runs with the same snapshot bytes, configuration and software
environment. Reusing the same receipts permits a byte comparison of the
manifests. When identical data is retrieved again, exclude only each source's
`retrieved_at` from the JSON comparison. Live queries can change as records
are corrected. Matching hashes establish file identity. They cannot establish
that sources cover the same dates or validate the safety proxy.

## Build the graph offline

Run `python -m pytest -q tests/test_graph_artifacts.py` for a synthetic GraphML
and CSV example. It builds and reloads a PyTorch Geometric graph in a temporary
directory and runs the autoencoder on CPU.

For a local rebuild, start with **one matching snapshot** of
`data/graphs/chicago_drive.graphml` and the following CSVs in `data/processed/`.
Use integer OSM node IDs throughout.

| Input | Required columns | Coverage |
| --- | --- | --- |
| `node_crime_events.csv` | `node_id,date` | One row per projected event, ISO dates in Chicago local time |
| `node_lighting.csv` | `node_id,lighting_score` | One score in [0, 1] per road node |
| `node_camera_score.csv` | `node_id,camera_score` | One score in [0, 1] per road node |

Use the complaint-based lighting output from `build_node_lighting` and the
speed camera output from `build_node_cameras`. The experimental network-degree
lighting script defaults to the same filename. Check which source you have before
rebuilding. The commands below overwrite their respective processed outputs.

```sh
python -m src.features.build_features
python -m src.features.normalize_features
python -m src.features.build_safety_score
python -m src.graph.build_pyg_graph
```

1. `node_features.csv` counts events by node. The seven columns in tensor order
   are `total_crimes`, `night_crimes`, `day_crimes`, `weekday_crimes`,
   `weekend_crimes`, `recent_30_days` and `recent_365_days`. Night starts at
   18:00 and ends at 06:00. Both lookbacks include the boundary and end at
   the latest event in the file.
2. `node_features_normalized.csv` standardizes each column over nodes with
   recorded events. This whole-snapshot scaling is for reconstruction.
   Predictive evaluation would require fitting on a training split.
3. `node_safety_score.csv` combines raw `total_crimes` with lighting and camera
   scores for the same observed nodes. It retains the existing hand-weighted
   proxy. Equal event counts yield zero relative hotspot contrast. The
   safety map uses this file too. The rebuild ignores legacy
   `node_crime_counts.csv` and `node_labels.csv` files.
4. `graph_data.pt` aligns raw, standardized and scored node sets by ID.
   Rows follow ascending numeric `node_id` order. Regenerate embeddings after
   rebuilding because old tensors followed GraphML insertion order.
   `edge_index` retains direction and parallel edges. Use `edge_key` with the
   original endpoint IDs to look up lengths and other metadata in GraphML.

For N nodes, `x` is N × 7 and `y` is N × 1. Use `coverage_mask` to select
nodes with recorded events. Uncovered nodes keep their edges and receive
zero placeholders in both tensors. These zeros carry no safety assessment. Missing labels on
observed nodes, unknown IDs and duplicate node rows fail the build. The proxy
includes crime inputs, so a model trained to reproduce it could learn the
formula without predicting future safety.

The four stages also accept `--directory DIR` to read and write processed
artifacts in one place. Use `--output-dir` to write a stage elsewhere and
point the following stage at its inputs explicitly. The graph-aware
commands accept `--graph FILE` for the road network.

## Training and figures

For a CPU file-handling check with the default graph paths, choose a fresh folder
for the checkpoint and embeddings. A full mask makes this short check work on
a tiny graph. Check the reconstruction protocol before using these outputs for
research.

```sh
python -m src.training.train_autoencoder --device cpu --epochs 1 --seed 7 --mask-ratio 1 --output outputs/smoke/weights.pt
python -m src.training.extract_embeddings --checkpoint outputs/smoke/weights.pt --output outputs/smoke/embeddings.pt
```


Use only locally produced graph, checkpoint and embedding files. The training
commands load tensors on CPU with restricted deserialization. Training accepts
`--device cpu`, `--epochs`, `--seed` and `--mask-ratio`. The offline test uses
one CPU epoch with full masking to exercise file handling on a six-node graph.
The existing training objective and empty-mask behavior still need P1.6 work.
The separate `src.training.create_masks` command writes a feature-level mask,
while training samples whole nodes. The extraction command accepts
`--graph` and `--checkpoint`.

Plots save to disk and close their figures by default. Add `--show` to display
a plot, or change `--dpi` to control image size. The following command uses the
local graph without downloading a network.

```sh
python -m src.visualization.plot_road_network --dpi 120 --output outputs/roads.png
```

The heatmaps and composite map accept `--input` for the node CSV. Embedding
visualization accepts `--embeddings` and a UMAP `--seed`.

# Data Sources

## Road Network

OpenStreetMap (OSM)

Obtained using OSMnx.

---

## Crime Data

Chicago Data Portal

Dataset:
Crimes - 2021 to Present

Used for:

- Crime density estimation
- Node crime projection

---

## Street Lighting

Chicago 311 Service Requests

Dataset:

Street Light Out Complaints

Used for:

- Street lighting quality estimation
- Lighting score computation

---

## Speed Cameras

Chicago Speed Camera Locations

Used for:

- Camera coverage estimation
- Speed camera proximity scores

---

# Visualizations

Current visualizations include:

- Chicago Road Network
- Crime Density Projection
- Street Lighting Quality Map
- Camera Coverage Map
- Composite Women's Safety Index

---
