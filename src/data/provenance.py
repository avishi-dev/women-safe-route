"""Optional receipt for one local data snapshot, bound to the exact input bytes."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def receipt(path: Path) -> Path:
    return path.with_name(path.name + ".source.json")


def write_source(path: Path, *, kind: str, url: str, query: dict) -> dict:
    record = {
        "kind": kind,
        "url": url,
        "query": query,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "sha256": file_hash(path),
    }
    receipt(path).write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return record


def describe_source(kind: str, path: Path) -> dict:
    """Keep local-only inputs usable without guessing when or how they were acquired."""
    checksum = file_hash(path)
    metadata = receipt(path)
    if not metadata.exists() and not metadata.is_symlink():
        return {
            "kind": kind,
            "sha256": checksum,
            "url": None,
            "query": None,
            "retrieved_at": None,
        }

    try:
        source = json.loads(metadata.read_text(encoding="utf-8"))
        if not isinstance(source, dict) or source.get("kind") != kind:
            raise ValueError(f"expected a {kind} record")
        if source.get("sha256") != checksum:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        timestamp = source.get("retrieved_at")
        if (
            not isinstance(timestamp, str)
            or datetime.fromisoformat(timestamp).tzinfo is None
        ):
            raise ValueError("expected retrieved_at with a time zone")
        url = source.get("url")
        if not isinstance(url, str) or not url.startswith("https://"):
            raise ValueError("expected an HTTPS source URL")
        if not isinstance(source.get("query"), dict):
            raise ValueError("expected a query object")
        return {
            key: source[key]
            for key in ("kind", "sha256", "retrieved_at", "url", "query")
        }
    except ValueError as exc:
        raise ValueError(f"{metadata}: invalid source record: {exc}") from exc
