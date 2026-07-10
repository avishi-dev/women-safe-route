import pandas as pd
import numpy as np

print("Loading node features...")

crime = pd.read_csv("data/processed/node_crime_counts.csv")
lighting = pd.read_csv("data/processed/node_lighting.csv")
camera = pd.read_csv("data/processed/node_camera_score.csv")

# ----------------------------------------------------
# Merge
# ----------------------------------------------------

df = crime.merge(lighting, on="node_id")
df = df.merge(camera, on="node_id")

# ----------------------------------------------------
# Normalize crime
# ----------------------------------------------------

crime = np.log1p(df["crime_count"])

crime = (crime - crime.min()) / (crime.max() - crime.min())

# emphasize only true hotspots
crime = crime ** 2.8

# ----------------------------------------------------
# Lighting
# ----------------------------------------------------

lighting = df["lighting_score"].clip(0,1)

# Chicago is well lit
lighting = 0.75 + 0.25*lighting

# ----------------------------------------------------
# Cameras
# ----------------------------------------------------

camera = df["camera_score"].clip(0,1)

camera = camera ** 0.8

# ----------------------------------------------------
# SAFETY MODEL
# ----------------------------------------------------

safety = (
    0.65
    + 0.18*lighting
    + 0.12*camera
    - 0.35*crime
)

# ----------------------------------------------------
# Clip
# ----------------------------------------------------

safety = np.clip(safety,0,1)

df["crime_score"] = crime
df["lighting_score"] = lighting
df["camera_score"] = camera
df["safety_score"] = safety

print(df["safety_score"].describe())

df.to_csv(
    "data/processed/node_safety_score.csv",
    index=False
)

print("Saved.")