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

## Prototype artifacts

The graph builder reads `data/graphs/chicago_drive.graphml`,
`data/processed/node_features_normalized.csv` and
`data/processed/node_labels.csv`. Its output is `data/processed/graph_data.pt`.
The input matrix contains standardized crime counts for seven categories
(total, night, day, weekday, weekend, recent 30 days and recent 365 days).
Lighting complaints and speed camera locations feed separate exploratory analyses.

The crime projection writes `node_crime_events.csv` and aggregation writes
`node_features.csv`. The composite index script still expects
`node_crime_counts.csv`. Rebuilding the full pipeline requires reconciling
these files and label coverage. The index writer produces
`node_safety_score.csv` while the graph builder expects `node_labels.csv`.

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
