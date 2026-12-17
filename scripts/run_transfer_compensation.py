"""Audit compensation in verified delayed-transfer fits on training data only."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import transfer_recovery
from autoformalism.staged_topology import content_hash
from scripts import run_transfer_recovery as upstream
from scripts.run_public_cstr_discovery import checkpoint


def _load(source, revisions, archive, prior, recovery):
    """Allow a new library version while binding the exact historical inputs."""
    current, entries = upstream._load(source, revisions, archive, prior)
    old = sealed_read(recovery / "plan.json")
    env = current["environment"] | {"src": old["environment"]["src"]}
    if content_hash(current | {"environment": env}) != old["artifact_sha256"]:
        raise ValueError("Changed transfer recovery plan or environment")
    summary = sealed_read(recovery / "summary.json")
    if (
        summary["plan"] != old["artifact_sha256"]
        or summary["screened"] != len(entries)
        or summary["training_only"] is not True
        or summary["promoted"] is not False
    ):
        raise ValueError("Inconsistent training recovery summary")
    identity = {
        "training_only": True,
        "promoted": False,
        "recovery": summary["artifact_sha256"],
        "environment": current["environment"],
        "launcher": content_hash(Path(__file__).read_text()),
    }
    return identity, entries, summary


def _verify(recovery: Path, entries: list, summary: dict):
    """Replay the earlier decisions from sealed checkpoints without fitting."""
    groups = upstream._groups(entries)
    if groups.keys() != summary["groups"].keys():
        raise ValueError("Different recovery groups")
    verified, receipts = {}, {}
    for key, args in sorted(groups.items()):
        records = {}

        def read(name, _compute, key=key, records=records):
            # The historical callback must never compute a missing record.
            path = recovery / key / f"{name}.json"
            record = sealed_read(path)
            if record["upstream"] != content_hash([summary["plan"], key, name]):
                raise ValueError("Different recovery checkpoint identity")
            receipts[path] = record["artifact_sha256"]
            if name != "pool":
                records[name] = record["result"]
            return record["result"]

        pool = transfer_recovery.run(*args, checkpoint=read)
        if content_hash(pool) != content_hash(summary["groups"][key]):
            raise ValueError("Different replayed transfer recovery summary")
        if set(records) != {
            b["checkpoint"] for b in pool["branches"] if "checkpoint" in b
        }:
            raise ValueError("Different recovery branches")
        verified[key] = (*args, pool, records)
    return verified, receipts


def run(
    source: Path,
    revisions: Path,
    archive: Path,
    recovery: Path,
    root: Path,
    prior: Path | None = None,
) -> dict:
    """Validate all previous groups before starting any new optimization."""
    from autoformalism.research import transfer_compensation as api

    paths = source, revisions, archive, prior, recovery
    for path in paths:
        if path and (
            path.resolve().is_relative_to(root.resolve())
            or root.resolve().is_relative_to(path.resolve())
        ):
            raise ValueError("Separate compensation output required")
    with _lock(root):
        identity, entries, summary = _load(*paths)
        print(f"Verifying {len(entries)} training records.", flush=True)
        groups, receipts = _verify(recovery, entries, summary)
        plan = sealed_write(
            root / "plan.json",
            identity
            | {
                "protocol": api.PROTOCOL,
                "checkpoints": {
                    str(p.relative_to(recovery)): digest
                    for p, digest in receipts.items()
                },
            },
        )
        results = {}
        for key, args in groups.items():

            def save(name, compute, key=key):
                print(f"{key[:10]} / {name[:10]}", flush=True)
                pin = content_hash([plan["artifact_sha256"], key, name])
                return checkpoint(root / key, name, pin, compute)

            result = api.run(*args, checkpoint=save)
            if (
                result["protocol"] != api.PROTOCOL
                or result["training_only"] is not True
                or result["promoted"] is not False
            ):
                raise ValueError("Invalid compensation review")
            results[key] = result
        if identity != _load(*paths)[0] or any(
            sealed_read(p)["artifact_sha256"] != digest
            for p, digest in receipts.items()
        ):
            raise ValueError("Changed compensation inputs or code")
        return sealed_write(
            root / "summary.json",
            {
                "plan": plan["artifact_sha256"],
                "protocol": api.PROTOCOL,
                "training_only": True,
                "promoted": False,
                "screened": len(entries),
                "groups": results,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "revisions", "archive", "recovery", "root", "prior"):
        parser.add_argument("--" + arg, type=Path, required=arg != "prior")
    summary = run(**vars(parser.parse_args()))
    for pool in summary["groups"].values():
        for r in pool["reviews"]:
            print(r["family"], r["status"], len(r["trials"]))
    print(summary["artifact_sha256"])
