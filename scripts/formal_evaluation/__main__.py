"""Publish a method, prepare a training audit, issue forecasts or score them."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.formal_tasks import prepare

from . import freeze, issue, requests, score
from .identity import DIGEST


def _parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    build = actions.add_parser(
        "freeze", help="Export an existing, verified training run"
    )
    build.add_argument("--source", required=True, type=Path)
    build.add_argument("--catalog", default=prepare.CATALOG, type=Path)
    train = actions.add_parser("prepare-training", help="Isolated public packets only")
    for sub in (build, train):
        sub.add_argument("--public", required=True, type=Path)
    predict = actions.add_parser(
        "issue", help="Schedules and fitted model archive only"
    )
    predict.add_argument("--workers", type=int, default=1)
    measure = actions.add_parser("score", help="Complete prediction manifest required")
    for sub in (build, train, predict, measure):
        sub.add_argument("--out", required=True, type=Path)
    for sub, fields in (
        (train, ["method"]),
        (predict, ["method", "requests"]),
        (measure, ["method", "requests", "predictions", "outcomes"]),
    ):
        for name in fields:
            sub.add_argument(f"--{name}", required=True, type=Path)
            sub.add_argument(f"--expect-{name}", required=True)
    return cli


def run(args: argparse.Namespace) -> dict:
    if args.action == "freeze":
        data = freeze.build(args.source, args.public, args.out, args.catalog)
        return {
            "method": data[DIGEST],
            "models": data["models"],
            "variants": len(data["tasks"]),
        }
    if args.action == "prepare-training":
        method = freeze.load(args.method, args.expect_method)
        return requests.training(method, args.public, args.out)
    batch = (args.method, args.expect_method, args.requests, args.expect_requests)
    if args.action == "issue":
        data = issue.issue(*batch, args.out, args.workers)
        rows = [v for q in data["predictions"].values() for v in q]
        return {
            "predictions": data[DIGEST],
            "events": len(rows),
            "failed": sum("failed" in r for r in rows),
            "fallbacks": sum(r.get("fallback", False) for r in rows),
        }
    report = score.evaluate(
        *batch,
        args.predictions,
        args.expect_predictions,
        args.outcomes,
        args.expect_outcomes,
        args.out,
    )
    return {
        "summary": report[DIGEST],
        **{
            key: report[key]
            for key in (
                "split",
                "variants",
                "mean",
                "panels",
                "panel_mean",
                "event_summary",
                "sources",
                "fallbacks",
                "diagnostics_available",
            )
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(_parser().parse_args()), indent=2, allow_nan=False))
