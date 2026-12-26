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
The import check covers the model, mask and loss modules. Some preprocessing
scripts still read or write files on import.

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
speed camera output from `build_node_cameras`. The experimental degree-based
lighting script writes the same filename. Check which source you have before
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
