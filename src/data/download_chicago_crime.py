import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
import json

# -------------------------------
# Configuration
# -------------------------------

API_URL = "https://data.cityofchicago.org/resource/ijzp-q8t2.json"

START_DATE = "2021-01-01T00:00:00"

PAGE_SIZE = 50000

OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "chicago_crime_2021_present.csv"
METADATA_PATH = OUTPUT_DIR / "download_metadata.json"

# -------------------------------
# Download
# -------------------------------

offset = 0
all_records = []

print("Downloading Chicago crime data...\n")

while True:

    params = {
        "$limit": PAGE_SIZE,
        "$offset": offset,
        "$where": f"date >= '{START_DATE}'",
        "$order": "date ASC",
        "$select": ",".join([
            "id",
            "date",
            "primary_type",
            "description",
            "location_description",
            "latitude",
            "longitude",
            "arrest",
            "domestic",
            "community_area",
            "ward",
            "district"
        ])
    }

    response = requests.get(API_URL, params=params)
    response.raise_for_status()

    batch = response.json()

    if len(batch) == 0:
        break

    all_records.extend(batch)

    print(f"Downloaded {len(all_records):,} records")

    offset += PAGE_SIZE

print("\nFinished downloading.")

# -------------------------------
# Save CSV
# -------------------------------

df = pd.DataFrame(all_records)

df.to_csv(CSV_PATH, index=False)

print(f"\nSaved CSV to:\n{CSV_PATH}")

# -------------------------------
# Save metadata
# -------------------------------

metadata = {
    "download_time": datetime.now().isoformat(),
    "api": API_URL,
    "records": len(df),
    "start_date": START_DATE,
    "page_size": PAGE_SIZE
}

with open(METADATA_PATH, "w") as f:
    json.dump(metadata, f, indent=4)

print(f"Saved metadata to:\n{METADATA_PATH}")

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst Five Rows:")
print(df.head())