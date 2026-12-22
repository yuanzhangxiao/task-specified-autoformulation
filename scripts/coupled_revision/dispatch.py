"""Deduplicate byte-identical provider requests outside the fitting process.

The physical manifest, original answer files and elapsed times remain intact.
Logical receipts reference those files. Costs are counted per real call and
separately per eligible case.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as api
from scripts.interaction_evidence import aces


def compact(root: Path):
    prepared = sealed_read(root / "prepare.json")
    index = sealed_read(root / "index.json")
    plan = api._load(root / "20b")
    if (
        prepared["batch"] != index["artifact_sha256"]
        or index["batch"] != content_hash(plan)
        or set(index["tasks"]) != set(plan["requests"])
    ):
        raise ValueError("Unbound requests")
    path = root / "dispatch"
    packets = {}
    unique = {}
    aliases = {}
    for label, body in sorted(plan["requests"].items()):
        key = json.dumps(body, allow_nan=False)
        peer = unique.setdefault(key, label)
        aliases[label] = peer
        if peer == label:
            packets[peer] = {
                "messages": body["messages"],
                "schema": body["response_format"]["json_schema"]["schema"],
            }
    with _lock(path):
        live = api.prepare(path / "20b", packets, keep_order=True)
        if any(
            json.dumps(plan["requests"][label]) != json.dumps(live["requests"][peer])
            for label, peer in aliases.items()
        ):
            raise ValueError("Nonidentical provider requests")
        return sealed_write(
            path / "mapping.json",
            {
                "aliases": aliases,
                "source": plan["sha256"],
                "physical": live["sha256"],
                "pinned": index["artifact_sha256"],
                "worker": api.digest(live),
            },
        )


def restore(root: Path):
    """Rebind the outer envelope to the full logical manifest, never edit a response."""
    mapping = compact(root)
    public = root / "dispatch" / "20b"
    _, log = api._collect(public)
    if any(v["status"] in ("pending", "reserved") for v in log.values()):
        raise ValueError("Incomplete generation records")
    receipts = {}
    dest = root / "20b" / "generate-responses"
    with _lock(dest):
        for label, peer in mapping["aliases"].items():
            raw = public / "generate-responses" / f"{peer}.json"
            answer = json.loads(raw.read_text())
            link = {
                "mapping": mapping["artifact_sha256"],
                "physical_label": peer,
                "physical_manifest": mapping["physical"],
                "raw_sha256": api._sha(raw),
                "physical_request_charged": peer == label,
            }
            item = answer | {"manifest_sha256": mapping["source"], "cache": link}
            row = sealed_write(dest / f"{label}.json", item)
            receipts[label] = row["artifact_sha256"]
        _, verified = api._collect(root / "20b")
        if any(
            verified[label] != log[peer] for label, peer in mapping["aliases"].items()
        ):
            raise ValueError("Cache differs from authenticated response")
        return sealed_write(
            root / "dispatch" / "receipts.json",
            {
                "mapping": mapping["artifact_sha256"],
                "receipts": receipts,
                "physical": log,
            },
        )


def inspect(root: Path):
    m = compact(root)
    print(
        json.dumps(
            {
                "eligible": len(m["aliases"]),
                "unique": len(set(m["aliases"].values())),
                "digest": m["worker"],
                "aliases": m["aliases"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "action", choices=["prepare", "submit", "status", "fetch", "restore"]
    )
    cli.add_argument("root", type=Path)
    place = cli.add_mutually_exclusive_group()
    place.add_argument(
        "--user-scratch",
        action="store_true",
        help="Store worker receipts on ACES user scratch.",
    )
    place.add_argument(
        "--home",
        action="store_true",
        help="Store small worker files on the separate ACES home filesystem.",
    )
    args = cli.parse_args()
    if args.home:
        api.GROUP = "/home/" + Path(api.GROUP).name
    if args.user_scratch:
        api.GROUP = "/scratch/user/" + Path(api.GROUP).name
    inspect(args.root)
    endpoint = args.root / "dispatch" / "20b"
    if args.action in ("submit", "status", "fetch"):
        sealed_write(
            endpoint.parent / "destination.json",
            {"root": api.GROUP, "worker": api.digest(api._load(endpoint))},
        )
    if args.action == "submit":
        aces.submit(endpoint)
    elif args.action in ("status", "fetch"):
        api.remote(endpoint, args.action)
    if args.action in ("restore", "fetch"):
        print(restore(args.root)["artifact_sha256"])
