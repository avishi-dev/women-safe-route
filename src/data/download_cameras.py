from pathlib import Path
import requests
import pandas as pd
from io import StringIO

URL = (
    "https://data.cityofchicago.org/resource/4i42-qv3h.csv"
    "?$select=latitude,longitude,address"
)

print("Downloading camera locations...")

response = requests.get(
    URL,
    verify=False,      # avoids macOS SSL issue
    timeout=30
)

response.raise_for_status()

df = pd.read_csv(
    StringIO(response.text)
)

df = df.dropna()

OUTPUT = Path("data/raw/chicago_cameras.csv")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(
    OUTPUT,
    index=False
)

print(df.head())
print()
print("Total Cameras:", len(df))
print("Saved to", OUTPUT)