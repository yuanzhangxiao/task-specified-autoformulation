"""Single-task public fit and blind numerical forecast, separate from scoring."""

import argparse
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release

from . import build, forecast, panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="step", required=True)
    train = cmd.add_parser("fit")
    train.add_argument("--root", required=True, type=Path)
    train.add_argument("public", type=Path)
    predict = cmd.add_parser("predict")
    predict.add_argument("--root", required=True, type=Path)
    predict.add_argument("--out", required=True, type=Path)
    predict.add_argument("requests", type=Path)
    args = parser.parse_args()
    if args.step == "fit":
        panel.valid(args.root, [args.public])
        text, rows = release.packet(args.public)
        saved = build.train(args.root, text, rows)
        print(saved["order"], saved["artifact_sha256"])
    else:
        if (
            args.out.resolve().is_relative_to(args.root.resolve())
            or args.requests.resolve() == args.out.resolve()
        ):
            raise ValueError("A separate output path is required")
        events = release.read_json(args.requests)
        report = forecast.predict(args.root, events)
        digest = sealed_write(
            args.out,
            locks.plain(
                {
                    "implementation": content_hash(forecast.identity()),
                    "requests": content_hash(events),
                    **report,
                }
            ),
        )
        print(digest["artifact_sha256"])


if __name__ == "__main__":
    main()
