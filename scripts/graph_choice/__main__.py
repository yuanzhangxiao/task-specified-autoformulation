"""Fit the shared graph choice on a prompt and a training file, or predict."""

import argparse
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_panel import panel
from scripts.graph_release import release

from . import commands, policy


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    tasks = cli.add_subparsers(dest="action", required=True)
    fit = tasks.add_parser("fit")
    fit.add_argument("--root", type=Path, required=True)
    fit.add_argument("public", type=Path)
    fit.add_argument(
        "--compare-commands",
        action="store_true",
        help="Compare feedback models on omitted training commands.",
    )
    predict = tasks.add_parser("predict")
    predict.add_argument("--root", type=Path, required=True)
    predict.add_argument("--out", type=Path, required=True)
    predict.add_argument("requests", type=Path)
    q = cli.parse_args()
    if q.action == "fit":
        panel.valid(q.root, [q.public])
        if not q.compare_commands and (q.root / commands.FOLDER).exists():
            raise ValueError("Existing comparison needs --compare-commands to resume")
        fit = policy.train(q.root, *release.packet(q.public))
        if q.compare_commands:
            decision = commands.review(q.root)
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
        strategy = commands if (q.root / commands.FOLDER).exists() else policy
        result = strategy.predict(q.root, data)
        saved = sealed_write(
            q.out,
            {
                **result,
                "requests": content_hash(data),
                "code": content_hash(strategy.identity()),
            },
        )
        print(saved["artifact_sha256"])


if __name__ == "__main__":
    main()
