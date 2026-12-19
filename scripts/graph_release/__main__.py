"""Train from a public folder or replay on post-start-outcome-free inputs."""

import argparse
import json
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash

from . import release


def main(args=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(required=True, dest="action")
    fit = cmds.add_parser("fit")
    fit.add_argument("--public", type=Path, required=True)
    fit.add_argument("--root", type=Path, required=True)
    predict = cmds.add_parser("predict")
    predict.add_argument("--export", type=Path, required=True)
    predict.add_argument("--events", type=Path, required=True)
    predict.add_argument("--out", type=Path)
    predict.add_argument("--alternative", type=int, default=0)
    p = cli.parse_args(args)
    if p.action == "fit":
        report = release.summary(release.fit_packet(p.root, p.public))
    else:
        trained = sealed_read(p.export)
        data = release.read_json(p.events)
        values = release.predict(trained, data, alternative=p.alternative)
        report = {
            "export": trained["artifact_sha256"],
            "events": content_hash(data),
            "alternative": p.alternative,
            "predictions": values,
        }
        if p.out:
            receipt = sealed_write(p.out, report)
            report = {
                "artifact_sha256": receipt["artifact_sha256"],
                "events": len(values),
            }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
