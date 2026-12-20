"""Command line for a single public packet or an entire training suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.graph_release import release

from . import rollout, suite


def main(args=None):
    cli = argparse.ArgumentParser(description=__doc__)
    tasks = cli.add_subparsers(dest="action", required=True)
    for name in ("run", "check"):
        cmd = tasks.add_parser(name)
        cmd.add_argument("--root", required=True, type=Path)
        if name == "run":
            cmd.add_argument("--workers", type=int, default=1)
        cmd.add_argument("packets", nargs="+", type=Path)
    ask = tasks.add_parser("predict")
    ask.add_argument("--model", required=True, type=Path)
    ask.add_argument("--requests", required=True, type=Path)
    ask.add_argument("--out", required=True, type=Path)
    ask.add_argument("--expected", required=True)
    a = cli.parse_args(args)
    if a.action == "predict":
        if (
            a.out.resolve().is_relative_to(a.model.resolve())
            or a.out.resolve() == a.requests.resolve()
        ):
            cli.error("Choose a separate output path")
        result = rollout.predict(a.model, release.read_json(a.requests), a.expected)
        print(sealed_write(a.out, result)["artifact_sha256"])
        return
    if a.action == "run":
        result = suite.run(a.root, a.packets, a.workers)
    else:
        _, result = suite.check(a.root, a.packets)
    print(json.dumps(result["summary"], indent=2, allow_nan=False))
    print(result["artifact_sha256"])


if __name__ == "__main__":
    main()
