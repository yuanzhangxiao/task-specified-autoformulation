"""Fit from a single public directory, then forecast an input-only batch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import release

from . import fit, issue


def main(args=None) -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit")
    train.add_argument("--public", type=Path, required=True)
    infer = commands.add_parser("predict")
    infer.add_argument("--events", type=Path, required=True)
    infer.add_argument("--out", type=Path, required=True)
    for p in (train, infer):
        p.add_argument("--root", required=True, type=Path)
    cfg = cli.parse_args(args)
    if cfg.command == "fit":
        r = fit.one(cfg.root, cfg.public)
        print(
            json.dumps(
                {
                    k: r[k]
                    for k in (
                        "original_route",
                        "order",
                        "scientific_report",
                        "artifact_sha256",
                    )
                }
                | {"reason": r["continuation"]["cause"]},
                indent=2,
            )
        )
        return
    if (
        cfg.out.resolve().is_relative_to(cfg.root.resolve())
        or cfg.out.resolve() == cfg.events.resolve()
    ):
        raise ValueError("Write the forecast separately from source files and fit")
    data = release.read_json(cfg.events)
    bundle = issue.context(cfg.root / "numerical", cfg.root / "base")
    result = issue.predict(bundle, data)
    record = sealed_write(
        cfg.out, {"forecast_method": content_hash(issue.identity()), **result}
    )
    print(
        json.dumps(
            {
                "sha256": record["artifact_sha256"],
                "methods": [r["method"] for r in result["forecasts"]],
                "assessment": result["scientific_review"]["assessment"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
