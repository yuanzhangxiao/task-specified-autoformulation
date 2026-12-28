"""Run as python -m scripts.physical_evidence."""

import argparse
import json
from pathlib import Path

from .protocol import run


def main():
    p = argparse.ArgumentParser(
        description="Physical measurement assessment for a frozen role"
    )
    commands = p.add_subparsers(dest="command", required=True)
    for name in ("plan", "assess"):
        sub = commands.add_parser(name)
        sub.add_argument("--question", required=True, type=Path)
        sub.add_argument("--dest", required=True, type=Path)
        sub.add_argument("--verify", action="store_true")
        if name == "assess":
            sub.add_argument("--pin", required=True)
            sub.add_argument("--measurement", required=True, type=Path)
    args = vars(p.parse_args())
    args.pop("command")
    print(json.dumps(run(**args), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
