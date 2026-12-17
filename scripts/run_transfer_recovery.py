"""Pool upstream alternatives from a sealed, training-only timing campaign."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import transfer_recovery as recovery
from autoformalism.staged_topology import content_hash
from scripts import run_decay_revisions as timing
from scripts.run_public_cstr_discovery import checkpoint


def _read(path: Path, key: str) -> dict:
    record = sealed_read(path)
    if (
        record["upstream"] != key
        or record["result"]["training_only"] is not True
        or record["result"]["promoted"] is not False
    ):
        raise ValueError("Changed upstream training receipt")
    return record["result"]


def _load(source: Path, revisions: Path, archive: Path, prior: Path | None):
    identity, jobs = timing._load(source, revisions, prior)
    plan = sealed_read(archive / "plan.json")
    if any(
        plan[k] != identity[k]
        for k in ("protocol", "training_only", "audit", "runtime")
    ):
        raise ValueError("Different training archive or numerical environment")
    inputs = {}
    entries = []
    for label, (case, record, protections) in jobs.items():
        key = content_hash([plan["artifact_sha256"], label])
        trial = _read(archive / "records" / f"{label}.json", key)
        selection = {"timing": content_hash(trial)}
        mediated = None
        if trial["status"] == "review_child":
            if trial["references"] != [record["fit"], *protections]:
                raise ValueError("Different timing references")
            mediated = _read(
                archive / "indirect" / f"{label}.json",
                content_hash([key, selection["timing"]]),
            )
            selection["indirect"] = content_hash(mediated)
        inputs[label] = selection
        entries.append((label, case, record, trial, mediated))
    return {
        "protocol": recovery.PROTOCOL,
        "training_only": True,
        "promoted": False,
        "archive": plan["artifact_sha256"],
        "inputs": inputs,
        "environment": identity,
        "launcher": content_hash(Path(__file__).read_text()),
    }, entries


def _groups(entries):
    """One common source receipt, equation structure and fold per recovery."""
    groups = {}
    for label, case, record, trial, mediated in entries:
        c, t = case.packet["contract"], case.packet["train"]
        candidates = {"ordinary": recovery.ordinary(c, case.spec, t, record)}
        if mediated is not None:
            candidates["mediated"] = recovery.mediated(c, case.spec, t, trial, mediated)
        for kind, src in candidates.items():
            if src is None:
                continue
            key = content_hash([kind, case.receipt, c, t, recovery.structure(src.spec)])
            groups.setdefault(key, (c, t, {}))[2][label] = src
    return groups


def run(
    source: Path, revisions: Path, archive: Path, root: Path, prior: Path | None = None
) -> dict:
    """Read no downstream fit results. Resume each upstream search independently."""
    for path in (source, revisions, archive, prior):
        if path and (
            path.resolve().is_relative_to(root.resolve())
            or root.resolve().is_relative_to(path.resolve())
        ):
            raise ValueError("Separate recovery output required")
    with _lock(root):
        identity, entries = _load(source, revisions, archive, prior)
        plan = sealed_write(root / "plan.json", identity)
        groups = _groups(entries)
        print(
            f"Checked {len(entries)} training records, found {len(groups)} pools.",
            flush=True,
        )
        results = {}
        for key, (contract, train, sources) in sorted(groups.items()):

            def save(name, compute, key=key):
                print(f"{key[:10]} / {name[:10]}", flush=True)
                pin = content_hash([plan["artifact_sha256"], key, name])
                return checkpoint(root / key, name, pin, compute)

            results[key] = recovery.run(contract, train, sources, checkpoint=save)
        if identity != _load(source, revisions, archive, prior)[0]:
            raise ValueError("Changed recovery inputs or code")
        return sealed_write(
            root / "summary.json",
            {
                "plan": plan["artifact_sha256"],
                "training_only": True,
                "promoted": False,
                "screened": len(entries),
                "groups": results,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "revisions", "archive", "root", "prior"):
        parser.add_argument("--" + arg, type=Path, required=arg != "prior")
    summary = run(**vars(parser.parse_args()))
    for pool in summary["groups"].values():
        for b in pool["branches"]:
            print(b["source"], b["arm"], b["status"], b["passing"])
    print(summary["artifact_sha256"])
