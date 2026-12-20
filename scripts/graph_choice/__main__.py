"""Fit the shared graph choice on a prompt and a training file, or predict."""

import argparse
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_gains import driver as gains
from scripts.graph_panel import panel
from scripts.graph_release import release

from . import bindings, commands, intervals, policy

OPTIONS = {
    gains: "--protect-inputs",
    commands: "--compare-commands",
    intervals: "--include-intervals",
    bindings: "--check-bindings",
}


def strategy(root):
    """Do not silently change an existing procedure or skip an incomplete fit."""
    candidates = [m for m in OPTIONS if (root / m.FOLDER).exists()]
    if len(candidates) > 1:
        raise ValueError("Conflicting review records")
    return candidates[0] if candidates else policy


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    tasks = cli.add_subparsers(dest="action", required=True)
    fit = tasks.add_parser("fit")
    fit.add_argument("--root", type=Path, required=True)
    fit.add_argument("public", type=Path)
    fit.set_defaults(procedure=policy)
    options = fit.add_mutually_exclusive_group()
    options.add_argument(
        "--include-intervals",
        action="store_const",
        dest="procedure",
        const=intervals,
        help="Fit on whole events using evidence within constant intervals.",
    )
    options.add_argument(
        "--compare-commands",
        action="store_const",
        dest="procedure",
        const=commands,
        help="Compare feedback models on omitted training commands.",
    )
    options.add_argument(
        "--check-bindings",
        action="store_const",
        dest="procedure",
        const=bindings,
        help="Check all bindings of an ambiguous schedule source.",
    )
    options.add_argument(
        "--protect-inputs",
        action="store_const",
        dest="procedure",
        const=gains,
        help="Fit protected gains on matched training interventions.",
    )
    predict = tasks.add_parser("predict")
    predict.add_argument("--root", type=Path, required=True)
    predict.add_argument("--out", type=Path, required=True)
    predict.add_argument("requests", type=Path)
    q = cli.parse_args()
    if q.action == "fit":
        panel.valid(q.root, [q.public])
        present = strategy(q.root)
        selected = q.procedure
        if present is not policy and present is not selected:
            required = OPTIONS[present]
            raise ValueError(f"Existing comparison needs {required} to resume")
        fit = policy.train(q.root, *release.packet(q.public))
        if selected is not policy:
            decision = selected.review(q.root)
            print(
                decision["choice"]["reason"],
                decision["choice"]["use"],
                decision["artifact_sha256"],
            )
        else:
            print(fit["name"], fit["review"]["accept"], fit["artifact_sha256"])
    else:
        if (
            q.out.resolve().is_relative_to(q.root.resolve())
            or q.out.resolve() == q.requests.resolve()
        ):
            raise ValueError("Separate output location required")
        data = release.read_json(q.requests)
        selected = strategy(q.root)
        result = selected.predict(q.root, data)
        saved = sealed_write(
            q.out,
            {
                **result,
                "requests": content_hash(data),
                "code": content_hash(selected.identity()),
            },
        )
        print(saved["artifact_sha256"])


if __name__ == "__main__":
    main()
