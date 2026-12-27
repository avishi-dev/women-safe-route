"""Shared argument and error handling for repository-root module commands."""

import argparse
import logging
from pathlib import Path
from xml.etree.ElementTree import ParseError

from networkx import NetworkXException

GRAPH = Path("data/graphs/chicago_drive.graphml")
PROCESSED = Path("data/processed")
RAW = Path("data/raw")
OUTPUTS = Path("outputs")


def parser(description: str, output: Path) -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"Destination folder (default: {output.parent})",
    )
    cli.add_argument(
        "--output",
        type=Path,
        help=f"Override full output path (default filename: {output.name})",
    )
    cli.set_defaults(filename=output.name, default_dir=output.parent)
    return cli


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing input: {path}")
    return path


def destination(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def run(cli, action, argv=None):
    args = cli.parse_args(argv)
    args.output_dir = args.output_dir or getattr(args, "directory", args.default_dir)
    args.output = args.output or args.output_dir / args.filename
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        if args.output.is_dir():
            raise ValueError(f"Expected an output file: {args.output}")
        for name, path in vars(args).items():
            if isinstance(path, Path) and name not in {
                "output",
                "output_dir",
                "directory",
                "default_dir",
            }:
                if path.resolve() == args.output.resolve():
                    raise ValueError(f"Output would overwrite input: {path}")
        for filename in getattr(args, "inputs", ()):
            if (args.directory / filename).resolve() == args.output.resolve():
                raise ValueError(f"Output would overwrite input: {filename}")
        action(args)
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        ParseError,
        NetworkXException,
    ) as exc:
        cli.error(str(exc))
    logging.getLogger(cli.prog).info("Saved %s", args.output)
