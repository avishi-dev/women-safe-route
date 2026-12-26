from pathlib import Path

import pandas as pd

from src.features.artifacts import FEATURES, PROCESSED, read_rows


def build_features(directory: Path = PROCESSED) -> pd.DataFrame:
    path = directory / "node_crime_events.csv"
    events = read_rows(path, ("date",))
    try:
        dates = pd.to_datetime(events["date"], format="ISO8601")
    except ValueError as exc:
        raise ValueError(f"{path}: invalid ISO date") from exc
    if dates.isna().any():
        raise ValueError(f"{path}: missing date")

    latest = dates.max()
    night = (dates.dt.hour >= 18) | (dates.dt.hour < 6)
    weekend = dates.dt.weekday >= 5
    flags = pd.DataFrame(
        {
            "total_crimes": 1,
            "night_crimes": night,
            "day_crimes": ~night,
            "weekday_crimes": ~weekend,
            "weekend_crimes": weekend,
            "recent_30_days": dates >= latest - pd.Timedelta(days=30),
            "recent_365_days": dates >= latest - pd.Timedelta(days=365),
        }
    )
    counts = flags.groupby(level="node_id").sum().loc[:, list(FEATURES)]
    counts.to_csv(directory / "node_features.csv")
    return counts


if __name__ == "__main__":
    build_features()
