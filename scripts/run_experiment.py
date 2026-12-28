#!/usr/bin/env python3
"""Run one checkpointed autoformalism experiment."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from autoformalism.execution import (
    arguments_from_namespace,
    build_experiment_parser,
    execute,
)


def main(*, default_resume: bool = False) -> None:
    """Parse arguments and run, dry-run, or resume an experiment."""
    if sys.argv[1:2] == ["discover"]:
        if not __package__:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from scripts.model_discovery.cli import main as discover

        discover(sys.argv[2:])
        return
    parser = build_experiment_parser(
        description=__doc__ or "Run an experiment.",
        default_resume=default_resume,
    )
    parser.epilog = "For public graph construction use run_experiment.py discover -h."
    result = execute(arguments_from_namespace(parser.parse_args()))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
