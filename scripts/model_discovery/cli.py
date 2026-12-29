"""Construct and audit a signed system from a public packet and a cited reading."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.discovery_llm import cli as hosted
from scripts.formal_evaluation import identity as ids
from scripts.function_revision import cli as functions
from scripts.function_revision import deploy as functional_forecast
from scripts.function_revision.runner import KIND
from scripts.verification_feedback import revise

from . import (
    compatibility,
    explain,
    forecast,
    measurement_review,
    pipeline,
    probe_readings,
    probes,
    sensors,
    units,
)


def fit_command(args: argparse.Namespace) -> dict:
    if args.function_expansion or args.function_reply:
        return functions.fit_command(args)
    if any(
        (
            args.model,
            args.repetition is not None,
            args.reply,
            args.live,
            args.llm_feedback,
        )
    ):
        return hosted.run(args)
    result = pipeline.run(
        args.packet,
        args.request,
        args.dest,
        controls=args.with_controls,
        order=args.order,
        verify=args.verify,
    )
    tag = explain.run(
        args.packet, args.request, args.dest, result[ids.DIGEST], verify=args.verify
    )
    return pipeline.summary(result) | {"interpretation": tag}


def _expanded(args: argparse.Namespace) -> bool:
    """Dispatch tagged exports only. Leave legacy validation to its own loader."""
    path = args.root / "result.json"
    return path.is_file() and ids.read(path, args.pin).get("kind") == KIND


def forecast_command(args: argparse.Namespace) -> dict:
    if _expanded(args):
        return functional_forecast.forecast_command(args)
    tag = forecast.run(
        args.packet, args.root, args.pin, args.schedules, args.dest, verify=args.verify
    )
    return {"forecasts": tag}


def review_command(args: argparse.Namespace) -> dict:
    if _expanded(args):
        return functional_forecast.review_command(args)
    return measurement_review.command(args)


def main(argv: list[str]) -> None:
    """Keep experiment dispatch separate from algorithm code and output identities."""
    parser = argparse.ArgumentParser(
        prog="run_experiment.py discover", description=__doc__
    )
    commands = parser.add_subparsers(dest="command", required=True)
    new = commands.add_parser(
        "fit", help="Fit, verify, revise, protect and select", allow_abbrev=False
    )
    new.add_argument("packet", type=Path, help="Four-file public training directory")
    new.add_argument(
        "request", type=Path, help="Cited reading and optional graph sketches"
    )
    new.add_argument("dest", type=Path, help="Dedicated checkpoint directory")
    new.add_argument(
        "--order", default="static", choices=sorted(set(revise.POLICIES) - {"refit"})
    )
    new.add_argument(
        "--with-controls",
        action="store_true",
        help="Also refit the original equations under the revision allowance",
    )
    new.add_argument(
        "--verify", action="store_true", help="Rebuild decisions from existing receipts"
    )
    new.set_defaults(run=fit_command)
    hosted.register(commands, new)
    functions.register(commands, new)
    predict = commands.add_parser("forecast", help="Issue sealed open-loop forecasts")
    predict.add_argument("packet", type=Path)
    predict.add_argument("root", type=Path, help="Completed discovery directory")
    predict.add_argument("pin", help="Digest returned by discover fit")
    predict.add_argument("schedules", type=Path)
    predict.add_argument("dest", type=Path)
    predict.add_argument("--verify", action="store_true")
    predict.set_defaults(run=forecast_command)
    check = commands.add_parser(
        "sensors",
        help="Test stored hidden states against extra measurements",
    )
    check.add_argument("packet", type=Path)
    check.add_argument("request", type=Path)
    check.add_argument("root", type=Path)
    check.add_argument("pin")
    check.add_argument("extra_packet", type=Path)
    check.add_argument(
        "reading", type=Path, help="Cited role table of the expanded training view"
    )
    check.add_argument("dest", type=Path)
    check.add_argument("--verify", action="store_true")
    check.set_defaults(run=sensors.command)
    compare = commands.add_parser(
        "order", help="Summarize order violations in a sealed sensor audit"
    )
    compare.add_argument("dest", type=Path, help="Directory containing sensors.json")
    compare.add_argument("pin", help="Digest returned by discover sensors")
    compare.add_argument("--verify", action="store_true")
    compare.set_defaults(run=compatibility.command)
    calibration = commands.add_parser(
        "units", help="Can a positive change of units explain the linked readings?"
    )
    calibration.add_argument("audit", type=Path, help="Sealed sensor directory")
    calibration.add_argument("pin", help="Digest returned by discover sensors")
    calibration.add_argument("dest", type=Path)
    calibration.add_argument(
        "--limits", type=Path, help="Optional absolute error budget"
    )
    calibration.add_argument("--verify", action="store_true")
    calibration.set_defaults(run=units.command)
    suggest = commands.add_parser(
        "design", help="Find distinguishing measurements before reading sensors"
    )
    suggest.add_argument("packet", type=Path)
    suggest.add_argument("dest", type=Path)
    suggest.add_argument(
        "--dossier",
        action="append",
        required=True,
        nargs=2,
        metavar=("FITS", "INTERPRETATION_PIN"),
    )
    suggest.add_argument("--verify", action="store_true")
    suggest.set_defaults(run=probes.command)
    evaluate = commands.add_parser("evaluate", help="Check a sealed measurement design")
    evaluate.add_argument("dest", type=Path)
    evaluate.add_argument("pin")
    evaluate.add_argument(
        "--audit",
        action="append",
        required=True,
        nargs=2,
        metavar=("SENSORS", "SENSOR_PIN"),
    )
    evaluate.add_argument("--verify", action="store_true")
    evaluate.set_defaults(run=probe_readings.command)
    review = commands.add_parser(
        "review", help="Explain the evidence and the limits of a fitted model"
    )
    review.add_argument("packet", type=Path)
    review.add_argument("root", type=Path)
    review.add_argument("pin")
    review.add_argument("interpretation")
    review.add_argument("--audit", nargs=2, metavar=("SENSORS", "SENSOR_PIN"))
    review.add_argument(
        "--limits", type=Path, help="Optional absolute errors tied to the sensor audit"
    )
    review.set_defaults(run=review_command)
    args = parser.parse_args(argv)
    print(json.dumps(args.run(args), indent=2, sort_keys=True, allow_nan=False))
