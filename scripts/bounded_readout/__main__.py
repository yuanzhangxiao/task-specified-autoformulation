"""CLI for bounded-readout numerical controls on training complements."""

import argparse
from pathlib import Path

from . import panel, score


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("fit", "issue", "score"))
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--cubic", type=Path)
    cli.add_argument("--cycle", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("paths", nargs="+", type=Path)
    args = cli.parse_args()
    if args.operation == "fit":
        if args.cubic is None or args.cycle is None:
            cli.error("Provide both --cubic and --cycle training panel roots")
        result = panel.fit(
            args.root,
            args.paths,
            {"cubic": args.cubic, "cycle": args.cycle},
            args.workers,
        )
    elif args.operation == "issue":
        result = panel.issue(args.root, args.paths)
    else:
        result = score.evaluate(args.root, args.paths)
    print(args.operation, result["artifact_sha256"])


if __name__ == "__main__":
    main()
