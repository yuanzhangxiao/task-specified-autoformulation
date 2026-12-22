"""Construct, revise, issue and check public training forecasts with one policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.graph_release import release

from . import audit, deliver, predict, run


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    sequence = {
        "construct": run.construct,
        "revise": run.revise,
        "issue": deliver.issue,
        "verify": audit.verify,
    }
    for name in ("run", *sequence, "rename", "detached"):
        c = actions.add_parser(name)
        c.add_argument("--root", type=Path, required=True)
        c.add_argument("--public", type=Path, required=True)
        c.add_argument("--workers", type=int, default=1)
    c = actions.add_parser("report")
    c.add_argument("--root", type=Path, required=True)
    c = actions.add_parser("effects")
    c.add_argument("--root", type=Path, required=True)
    c.add_argument("--workers", type=int, default=1)
    c = actions.add_parser("predict")
    for name in ("model", "requests", "out"):
        c.add_argument("--" + name, type=Path, required=True)
    c.add_argument("--expected", required=True)
    a = p.parse_args(argv)
    if a.action == "predict":
        if (
            a.out.resolve().is_relative_to(a.model.resolve())
            or a.out.resolve() == a.requests.resolve()
        ):
            p.error("Choose a separate output path")
        answer = predict.predict(a.model, a.expected, release.read_json(a.requests))
        print(sealed_write(a.out, answer)["artifact_sha256"])
        return
    if a.action == "report":
        from . import report

        print(report.render(a.root))
        return
    if a.workers < 1:
        p.error("Use positive worker count")
    if a.action == "effects":
        from . import effects

        print(effects.measure(a.root, a.workers)["artifact_sha256"])
        return
    if a.action == "rename":
        from . import blind

        sequence["rename"] = blind.verify
    if a.action == "detached":
        from . import detached

        sequence["detached"] = detached.test
    for name, fn in sequence.items():
        if a.action in {"run", name}:
            result = fn(a.root, a.public, a.workers)
            print(
                json.dumps({"phase": name, "stamp": result["artifact_sha256"]}),
                flush=True,
            )


if __name__ == "__main__":
    main()
