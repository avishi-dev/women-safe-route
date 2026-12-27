"""Bounded Chicago Data Portal downloads. Install a CSV only after the final page."""

import json
import time
from datetime import date, datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import requests

from src.cli import RAW, destination, parser, positive, run
from src.data.provenance import file_hash, write_source

FIELDS = {
    "crime": (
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
        "district",
    ),
    "lighting": ("latitude", "longitude", "created_date", "status", "sr_type"),
    "cameras": ("latitude", "longitude", "address"),
}
DATES = {"crime": "date", "lighting": "created_date"}
STREET_OUTAGE = "Street Light Out Complaint"
TYPES = (STREET_OUTAGE, "Alley Light Out Complaint", "Viaduct Light Out Complaint")


def fetch_page(url, params, timeout):
    error = "request failed"
    for attempt in range(3):
        try:
            response = requests.get(
                url, params=params, timeout=timeout, verify=True, allow_redirects=False
            )
            if response.status_code == 200:
                try:
                    return response.json()
                except ValueError as exc:
                    raise ValueError(
                        f"{url}: invalid JSON at offset {params['$offset']}"
                    ) from exc
            if response.status_code not in (408, 429, 500, 502, 503, 504):
                raise ValueError(f"{url}: unexpected HTTP {response.status_code}")
            error = f"HTTP {response.status_code}"
        except requests.exceptions.SSLError as exc:
            raise ValueError(
                f"{url}: TLS verification failed. Check the local CA bundle."
            ) from exc
        except (requests.Timeout, requests.ConnectionError) as exc:
            error = str(exc)
        if attempt < 2:
            time.sleep(2**attempt)
    raise RuntimeError(f"{url}: request failed after 3 attempts: {error}")


def query(kind, args):
    params = {"$select": ",".join(FIELDS[kind]), "$order": ":id ASC"}
    if kind in DATES:
        column = DATES[kind]
        if args.end and args.end <= args.start:
            raise ValueError("--end must be later than --start")
        where = f"{column} >= '{args.start}T00:00:00'"
        if args.end:
            where += f" AND {column} < '{args.end}T00:00:00'"
        if kind == "lighting":
            where += " AND sr_type IN (" + ",".join(f"'{name}'" for name in TYPES) + ")"
        params["$where"] = where
        params["$order"] = f"{column} ASC, " + (
            "id ASC" if kind == "crime" else ":id ASC"
        )
    return params


def validate_page(kind, rows):
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{kind}: expected a JSON array of objects")
    if any(
        any(isinstance(value, (list, dict)) for value in row.values()) for row in rows
    ):
        raise ValueError(f"{kind}: expected scalar field values")
    frame = pd.DataFrame(rows)
    required = {"latitude", "longitude"}
    if kind == "crime":
        required.update(("id", "date", "primary_type"))
    if kind == "lighting":
        required.update(("created_date", "status", "sr_type"))
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{kind}: missing fields {sorted(missing)}")
    if kind == "cameras" and "address" not in frame:
        raise ValueError("cameras: missing address column")
    for field in required.difference(("latitude", "longitude")):
        if frame[field].astype("string").fillna("").str.strip().eq("").to_numpy().any():
            raise ValueError(f"{kind}: missing {field}")
    if kind in DATES:
        try:
            dates = pd.to_datetime(frame[DATES[kind]], format="ISO8601")
        except ValueError as exc:
            raise ValueError(f"{kind}: invalid ISO date in {DATES[kind]}") from exc
        if pd.isna(dates).to_numpy().any():
            raise ValueError(f"{kind}: missing {DATES[kind]}")
    for field, bound in (("latitude", 90), ("longitude", 180)):
        values = pd.Series(pd.to_numeric(frame[field], errors="raise"))
        if not values.dropna().between(-bound, bound).all():
            raise ValueError(f"{kind}: invalid {field}")
    # Socrata omits null fields. Keep unlocated events for the raw snapshot,
    # but refuse a broken feed with no usable coordinates.
    if frame[["latitude", "longitude"]].dropna().empty:
        raise ValueError(f"{kind}: no usable coordinate pairs")
    return frame.reindex(columns=list(FIELDS[kind]))


def save_pages(kind, url, args):
    if args.page_size > 50000:
        raise ValueError("--page-size cannot exceed 50000")
    params = query(kind, args)
    output = args.output
    metadata = output.with_name("download_metadata.json")
    if kind == "crime" and (
        output.resolve() == metadata.resolve() or metadata.is_dir()
    ):
        raise ValueError(
            "Crime CSV and download_metadata.json must have different paths"
        )
    total = 0
    previous_page = None
    temporary = None
    try:
        for page in range(args.max_pages):
            params = {
                **params,
                "$offset": page * args.page_size,
                "$limit": args.page_size,
            }
            rows = fetch_page(url, params, args.timeout)
            if rows == []:
                break
            frame = validate_page(kind, rows)
            if len(frame) == args.page_size:
                if rows == previous_page:
                    raise ValueError(
                        f"{kind}: server repeated a full page at offset {params['$offset']}"
                    )
                previous_page = rows
            if len(frame) > args.page_size:
                raise ValueError("Server exceeded the requested page size")
            if temporary is None:
                # Stage on the destination filesystem, even for a new output tree.
                parent = next(
                    folder for folder in output.absolute().parents if folder.is_dir()
                )
                with NamedTemporaryFile(dir=parent, delete=False) as stream:
                    temporary = Path(stream.name)
            frame.to_csv(temporary, mode="a", index=False, header=total == 0)
            total += len(frame)
            if len(frame) < args.page_size:
                break
        else:
            raise ValueError(
                "Reached --max-pages with a full page. Narrow the dates or raise the limit"
            )
        if temporary is None:
            raise ValueError(f"{kind}: empty response, check the requested window")
        temporary.replace(destination(output))
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    used_query = {k: v for k, v in params.items() if k != "$offset"}
    details = None
    if args.record_source:
        details = write_source(output, kind=kind, url=url, query=used_query)

    if kind == "crime":
        metadata_fields = {
            "download_time": details["retrieved_at"]
            if details
            else datetime.now(timezone.utc).isoformat(),
            "api": url,
            "records": total,
            "start_date": args.start.isoformat(),
            "end_date": args.end.isoformat() if args.end else None,
            "page_size": args.page_size,
            "query": used_query,
            "columns": list(FIELDS[kind]),
            "sha256": details["sha256"] if details else file_hash(output),
        }
        metadata.write_text(json.dumps(metadata_fields, indent=2) + "\n")


def download(kind: str, url: str, filename: str, argv=None):
    cli = parser(f"Download Chicago {kind} records", RAW / filename)
    cli.add_argument("--page-size", type=positive, default=50000)
    cli.add_argument(
        "--record-source",
        action="store_true",
        help="Write a hash-bound .source.json beside the CSV for preprocessing",
    )
    cli.add_argument("--max-pages", type=positive, default=100)
    cli.add_argument("--timeout", type=positive, default=30, help="Seconds per request")
    if kind in DATES:
        cli.add_argument(
            "--start",
            "--start-date",
            type=date.fromisoformat,
            default=date(2021 if kind == "crime" else 2024, 1, 1),
        )
        cli.add_argument(
            "--end",
            "--end-date",
            type=date.fromisoformat,
            help="Exclusive end date (YYYY-MM-DD)",
        )
    run(cli, lambda args: save_pages(kind, url, args), argv)
