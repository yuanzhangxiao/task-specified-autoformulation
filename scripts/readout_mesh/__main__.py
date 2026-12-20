"""Extend numerical verification without refitting a single coefficient."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import study


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("paths", type=Path, nargs="+")
    args = cli.parse_args()
    print(
        study.assess(args.root, args.source, args.paths, args.workers)[
            "artifact_sha256"
        ],
        flush=True,
    )
    print(
        study.issue(args.root, args.paths, args.workers)["artifact_sha256"], flush=True
    )
    print(study.compare(args.root, args.paths)["artifact_sha256"], flush=True)


if __name__ == "__main__":
    main()
