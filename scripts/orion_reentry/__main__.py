"""Fit or load a public training packet. Forecast input-only requests if supplied."""

import argparse
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import release
from scripts.orion_grouped import cold

from . import fit, predict, verify


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--prior", nargs=2, metavar=("FAMILY", "DIRECTORY"))
    cli.add_argument("--requests", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("public", type=Path)
    args = cli.parse_args()
    if bool(args.requests) != bool(args.out):
        cli.error("--requests and --out must be supplied together")
    prior = (args.prior[0], Path(args.prior[1])) if args.prior else None
    sources = [args.public] + ([prior[1]] if prior else [])
    cold.separate(args.root, sources)
    if args.out:
        cold.separate(args.out, [*sources, args.root, args.requests])
    fn = verify if args.verify else fit
    record = fn(*release.packet(args.public), checkpoint=args.root, prior=prior)
    print(record["artifact_sha256"], record.get("abstain", record.get("slots")))
    if args.requests:
        requests = release.read_json(args.requests)
        if not isinstance(requests, list) or not requests:
            raise ValueError("Expected a list of requests")
        replies = []
        for q in requests:
            try:
                replies.append({"predicted": predict(record, q)})
            except (ArithmeticError, ValueError) as exc:
                replies.append({"failure": str(exc)})
        sealed_write(
            args.out,
            {
                "decision": record["artifact_sha256"],
                "requests": content_hash(requests),
                "responses": replies,
                "scientific_assessment": "unresolved",
            },
        )


if __name__ == "__main__":
    main()
