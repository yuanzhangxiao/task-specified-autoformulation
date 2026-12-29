"""Opt-in extra fits after ordinary discovery, or a separate sealed continuation."""

from __future__ import annotations

from pathlib import Path

from scripts.discovery_llm import cli as hosted
from scripts.discovery_llm import runner as base_runner
from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import fit, inputs, pipeline
from scripts.verification_feedback import revise

from . import runner


def register(commands, initial):
    help_text = (
        "After graph revision, compare coefficient refitting and a fixed library. "
        "Auto may request three analytic shapes in one extra turn."
    )
    initial.add_argument(
        "--function-expansion",
        nargs="?",
        const="auto",
        choices=runner.MODES,
        help=help_text,
    )
    initial.add_argument(
        "--function-reply",
        nargs=2,
        metavar=("RESPONSES", "PIN"),
        help="Import only the post-fit function response",
    )
    step = commands.add_parser(
        "expand", help="Continue from a sealed discovery fit", allow_abbrev=False
    )
    step.add_argument("packet", type=Path)
    step.add_argument("request", type=Path)
    step.add_argument("base", type=Path)
    step.add_argument("pin", help="Digest returned by the original discover fit")
    step.add_argument("dest", type=Path)
    step.add_argument("--mode", choices=runner.MODES, default="auto", help=help_text)
    hosted.select(step, required=False)
    mode = step.add_mutually_exclusive_group()
    mode.add_argument(
        "--reply", "--function-reply", nargs=2, metavar=("RESPONSES", "PIN")
    )
    mode.add_argument("--live", action="store_true")
    step.add_argument("--verify", action="store_true")
    step.set_defaults(run=expand_command)


def _reply(raw):
    return (Path(raw[0]), raw[1]) if raw else None


def expand_command(args):
    return runner.expand(
        args.packet,
        args.request,
        args.base,
        args.pin,
        args.dest,
        mode=args.mode,
        model=args.model,
        repetition=args.repetition,
        reply=_reply(args.reply),
        verify=args.verify,
        live=args.live,
    )


def fit_command(args):
    mode = args.function_expansion
    online = mode == "auto"
    if (
        not mode
        or (online and not args.model)
        or args.order != "static"
        or (
            not args.model
            and (
                args.reply
                or args.llm_feedback
                or args.repetition is not None
                or args.live
            )
        )
        or (args.function_reply and (not online or args.live or args.verify))
        or (args.verify and (args.reply or args.live))
        or (args.with_controls and args.llm_feedback)
    ):
        raise ValueError(
            "Check expansion mode, model, fixed order, controls and reply flags"
        )
    fit.workspace(args.packet, args.dest, args.verify, "result.json")
    root = args.dest / "base"
    # A run that already requested feedback must never regenerate its antecedent.
    resumed = (args.dest / "screen.json").exists() or (
        args.dest / "result.json"
    ).exists()
    check = args.verify or resumed
    if check and not (root / "result.json").is_file():
        raise ValueError("Missing sealed base fit")
    launch = {
        "kind": runner.KIND,
        "identity": inputs.fingerprint(args.packet, args.request),
        "code": runner.sources(),
        "mode": mode,
        "model": args.model,
        "repetition": args.repetition or 0,
        "controls": args.with_controls,
        "llm_feedback": args.llm_feedback,
    }
    revise.record(args.dest, "launch", launch, check)
    if args.model:
        replies = tuple(_reply(raw) for raw in args.reply or ())
        # Re-supplied previous batches must match their immutable local receipts.
        if resumed:
            from scripts.discovery_llm import protocol as p

            seen = set()
            for source, tag in replies:
                data = p.load(source, tag)
                if tag in seen or not any(
                    p.digest(p.load(path)) == p.digest(data)
                    for path in (root / "language").glob("*/responses.json")
                ):
                    raise ValueError("Repeated or mismatched base response")
                seen.add(tag)
            replies = ()
        start = base_runner.run(
            args.packet,
            args.request,
            root,
            model=args.model,
            repetition=args.repetition or 0,
            iterative=args.llm_feedback,
            replies=replies,
            live=args.live and not check,
            verify=check,
            controls=args.with_controls,
        )
        if start["status"] == "awaiting_responses":
            if args.function_reply:
                raise ValueError("A function reply cannot precede graph fitting")
            return start | {"stage": "graph"}
    else:
        start = pipeline.run(
            args.packet, args.request, root, controls=args.with_controls, verify=check
        )
    return runner.expand(
        args.packet,
        args.request,
        root,
        start[ids.DIGEST],
        args.dest,
        mode=mode,
        model=args.model if online else None,
        repetition=args.repetition if online else None,
        reply=_reply(args.function_reply),
        live=online and args.live,
        verify=args.verify,
    )
