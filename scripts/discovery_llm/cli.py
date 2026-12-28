"""Register explicit model choices without changing the default discovery run."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import protocol as p
from . import runner


def select(parser: argparse.ArgumentParser, *, required: bool) -> None:
    parser.add_argument(
        "--model",
        choices=sorted(p.MODELS),
        required=required,
        help="Select a hosted producer. No calls without --live",
    )
    parser.add_argument("--repetition", type=int, choices=p.SPEC["repetitions"])


def register(commands, fit: argparse.ArgumentParser) -> None:
    new = commands.add_parser("llm-plan", help="Prepare four public sketch requests")
    new.add_argument("packet", type=Path)
    new.add_argument("dest", type=Path, help="Output plan JSON file")
    select(new, required=True)
    new.set_defaults(
        run=lambda a: runner.plan(a.packet, a.dest, a.model, a.repetition or 0)
    )
    info = commands.add_parser("llm-settings", help="Show the shared hosted settings")
    info.set_defaults(run=lambda _: {"sha256": p.SETTINGS_SHA, "settings": p.SETTINGS})
    select(fit, required=False)
    fit.add_argument(
        "--llm-feedback",
        action="store_true",
        help="Invite one graph per actionable batch from training feedback",
    )
    mode = fit.add_mutually_exclusive_group()
    mode.add_argument(
        "--reply",
        nargs=2,
        action="append",
        metavar=("RESPONSES", "PIN"),
        help="Import a verified collector output. Repeat for additional turns",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Permit hosted inference in this process, including any feedback turns",
    )


def run(args: argparse.Namespace) -> dict:
    if not args.model or args.order != "static":
        raise ValueError("Hosted options require --model and fixed base ordering")
    return runner.run(
        args.packet,
        args.request,
        args.dest,
        model=args.model,
        repetition=args.repetition or 0,
        iterative=args.llm_feedback,
        live=args.live,
        controls=args.with_controls,
        replies=tuple((Path(f), tag) for f, tag in args.reply or []),
        verify=args.verify,
    )
