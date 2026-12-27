from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.cli import destination, parser, run
from src.features.artifacts import PROCESSED, read_counts


def normalize_features(
    directory: Path = PROCESSED, *, output: Path | None = None
) -> pd.DataFrame:
    counts = read_counts(directory)
    normalized = pd.DataFrame(
        StandardScaler().fit_transform(counts),
        index=counts.index,
        columns=counts.columns,
    )
    normalized.to_csv(destination(output or directory / "node_features_normalized.csv"))
    return normalized


def main(argv=None):
    cli = parser("Normalize features", PROCESSED / "node_features_normalized.csv")
    cli.add_argument(
        "--directory",
        type=Path,
        default=PROCESSED,
        help="Processed CSV input directory",
    )
    cli.set_defaults(inputs=("node_features.csv",))
    run(
        cli,
        lambda args: normalize_features(directory=args.directory, output=args.output),
        argv,
    )


if __name__ == "__main__":
    main()
