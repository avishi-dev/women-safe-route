from pathlib import Path

import pandas as pd

from src.cli import destination, parser, run
from src.features.artifacts import FEATURES, PROCESSED, read_rows

LOOKBACK_DAYS = (30, 365)


def build_features(
    directory: Path = PROCESSED, *, output: Path | None = None
) -> pd.DataFrame:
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
            **{
                f"recent_{days}_days": dates >= latest - pd.Timedelta(days=days)
                for days in LOOKBACK_DAYS
            },
        }
    )
    counts = flags.groupby(level="node_id").sum().loc[:, list(FEATURES)]
    counts.to_csv(destination(output or directory / "node_features.csv"))
    return counts


def main(argv=None):
    cli = parser("Build features", PROCESSED / "node_features.csv")
    cli.add_argument(
        "--directory",
        type=Path,
        default=PROCESSED,
        help="Processed CSV input directory",
    )
    cli.set_defaults(inputs=("node_crime_events.csv",))
    run(
        cli,
        lambda args: build_features(directory=args.directory, output=args.output),
        argv,
    )


if __name__ == "__main__":
    main()
