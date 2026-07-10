# Women Safe Route

A Graph Neural Network-based route recommendation system that models urban safety at the road-network level to generate safer routes for women.

Instead of relying only on shortest distance, this project constructs a city-wide road graph where every intersection is represented as a node enriched with real-world safety indicators such as crime history, street lighting, and surveillance camera coverage.

The final objective is to train a Graph Attention Network (GAT) that learns spatial safety patterns and recommends routes that maximize user safety while maintaining practical travel distances.

---

# Project Status

## Completed

- Road network construction from OpenStreetMap
- Chicago crime data collection
- Chicago street lighting data collection
- Chicago speed camera data collection
- Crime projection onto nearest road nodes
- Street lighting projection onto road graph
- Camera coverage projection onto road graph
- Node feature engineering
- Graph construction using PyTorch Geometric
- Composite safety index generation
- Visualization of all safety features

## In Progress

- Graph Attention Network training
- Learned safety score prediction
- Safe route recommendation engine

---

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

## Surveillance Cameras

Chicago Speed Camera Locations

Used for:

- Camera coverage estimation
- CCTV safety feature generation

---

# Current Pipeline

```
Raw City Data
      │
      ▼
Road Graph (OpenStreetMap)
      │
      ▼
Project Features onto Road Nodes
      │
      ├── Crime Score
      ├── Lighting Score
      └── Camera Score
      │
      ▼
Node Feature Matrix
      │
      ▼
PyTorch Geometric Graph
      │
      ▼
Graph Attention Network (Next Phase)
      │
      ▼
Predicted Safety Score
      │
      ▼
Safe Route Recommendation
```

---

# Current Features

Every road node currently contains:

| Feature | Description |
|----------|-------------|
| Crime Score | Historical crime intensity around node |
| Lighting Score | Estimated street lighting quality |
| Camera Score | CCTV/speed camera coverage |
| Latitude | Geographic coordinate |
| Longitude | Geographic coordinate |

These features are stored as node attributes for GNN training.

---

# Visualizations

Current visualizations include:

- Chicago Road Network
- Crime Density Projection
- Street Lighting Quality Map
- Camera Coverage Map
- Composite Women's Safety Index

---

# Repository Structure

```
data/
│
├── raw/
│   ├── chicago_crime_raw.csv
│   ├── chicago_lighting.csv
│   ├── chicago_cameras.csv
│
├── processed/
│   ├── graph_data.pt
│   ├── node_crime_counts.csv
│   ├── node_lighting.csv
│   ├── node_camera_score.csv
│   ├── node_safety_score.csv
│
└── graphs/
    └── chicago_drive.graphml

src/

├── data/
│   ├── download_chicago_crime.py
│   ├── download_lighting.py
│   ├── download_cameras.py
│
├── graph/
│   ├── download_road_network.py
│   ├── project_crimes_to_nodes.py
│   ├── build_pyg_graph.py
│
├── features/
│   ├── build_node_lighting.py
│   ├── build_node_cameras.py
│   ├── build_safety_score.py
│
├── visualization/
│   ├── crime_heatmap.py
│   ├── lighting_heatmap.py
│   ├── camera_heatmap.py
│   ├── safety_map.py
│
├── training/
│
└── models/
```

---

# Tech Stack

- Python
- PyTorch
- PyTorch Geometric
- NetworkX
- OSMnx
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

---

# Next Milestones

- Train Graph Attention Network (GAT)
- Learn node-level safety embeddings
- Predict safety scores without hand-crafted weighting
- Build safety-aware A* route planner
- Deploy interactive map interface

---

# Long-Term Vision

The completed system will recommend routes by jointly optimizing:

- Personal safety
- Travel distance
- Travel time

using learned graph representations instead of manually engineered heuristics.

The architecture is designed to support future safety indicators such as:

- Crowd density
- Police patrol frequency
- Public transport availability
- Time of day
- Weather conditions
- Event-based congestion
- Emergency services proximity