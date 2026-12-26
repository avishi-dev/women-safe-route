from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.features.artifacts import PROCESSED, read_counts


def normalize_features(directory: Path = PROCESSED) -> pd.DataFrame:
    counts = read_counts(directory)
    normalized = pd.DataFrame(
        StandardScaler().fit_transform(counts),
        index=counts.index,
        columns=counts.columns,
    )
    normalized.to_csv(directory / "node_features_normalized.csv")
    return normalized


if __name__ == "__main__":
    normalize_features()
