from pathlib import Path
import requests
import pandas as pd

OUTPUT = Path("data/raw/chicago_lighting.csv")

BASE_URL = "https://data.cityofchicago.org/resource/v6vf-nfxy.json"

LIMIT = 50000

params = {

    "$select": """
        latitude,
        longitude,
        created_date,
        status,
        sr_type
    """,

    "$where": """
        created_date >= '2024-01-01T00:00:00'
        AND (
            sr_type='Street Light Out Complaint'
            OR sr_type='Alley Light Out Complaint'
            OR sr_type='Viaduct Light Out Complaint'
        )
    """,

    "$limit": LIMIT
}

print("Downloading recent lighting complaints...")

response = requests.get(BASE_URL, params=params)
response.raise_for_status()

df = pd.DataFrame(response.json())

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(
    OUTPUT,
    index=False
)

print(f"\nDownloaded {len(df):,} lighting complaints\n")

print(df.head())

print(f"\nSaved to {OUTPUT}")