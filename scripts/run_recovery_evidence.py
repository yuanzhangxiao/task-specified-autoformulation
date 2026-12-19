"""Replay the frozen fitting census and audit conditional posterior coverage."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import (
    coverage_controls,
    diagnosis_archive,
    diagnosis_controls,
    mechanism_controls,
    recovery_census,
    recovery_evidence,
    search_certificate,
    specification_contrast,
    specification_diagnosis,
)
from scripts.run_public_cstr_discovery import checkpoint


def _verify(fits: Path, cases: dict) -> tuple[dict, dict]:
    """Require the entire training lock before opening any assessment event."""
    lock = sealed_read(fits / "locked.json")
    plan = sealed_read(fits / "plan.json")
    if (
        lock["plan"] != plan["artifact_sha256"]
        or plan["inputs"] != content_hash(cases)
        or plan["implementation"] != recovery_census.implementation()
        or plan["labels"] != sorted(cases)
        or lock["choices"].keys() != cases.keys()
        or not plan["training_only"]
    ):
        raise ValueError("Stale fitting lock")
    pools = {}
    for label, case in cases.items():
        pools[label] = []
        for i, (root, digest) in enumerate(
            zip(case["roots"], lock["choices"][label], strict=True)
        ):
            p = sealed_read(fits / label / str(i) / "pool.json")
            if (
                p["artifact_sha256"] != digest
                or p["plan"] != lock["plan"]
                or p["label"] != label
                or p["names"] != root["names"]
                or p["model"] != root["model"]["artifact_sha256"]
            ):
                raise ValueError("Substituted rival pool")
            pools[label].append(p)
    return lock, pools


def _case(root, key, case, pools, label, previous, source):
    if not pools:
        return {"status": "no selected fit", "reason": case["reason"]}
    old, rows, record = recovery_census.joint.pilot.archive(previous, source, label)
    if (
        record["choice"] != case["prior"]
        or case["inputs"] != record["fitting"]
        or [e["trajectory_id"] for e in rows] != case["inputs"]["omitted"]
        or not any(
            "previous" in r["names"] and r["model"] == old for r in case["roots"]
        )
    ):
        raise ValueError("Changed training assessment")
    data = [recovery_census.joint.integrated_forecast.inputs(e) for e in rows]
    predictions = checkpoint(
        root,
        label + "/predictions",
        key,
        partial(recovery_evidence.forecast, case, pools, data),
    )
    record = checkpoint(
        root,
        label + "/assessment",
        key,
        partial(recovery_evidence.assess, predictions, rows),
    )
    return record | {"audit": recovery_evidence.audit(record)}


def run(
    root: Path,
    *,
    fits: Path | None = None,
    source: Path | None = None,
    orion: Path | None = None,
    previous: Path | None = None,
) -> dict:
    """Run controls alone or with all authenticated training assessments."""
    if len({x is None for x in [fits, source, orion, previous]}) != 1:
        raise ValueError("Specify all fitting sources together")
    cases = {}
    lock = None
    if fits:
        cases = recovery_census.inventory(source, orion, previous)
        lock, pools = _verify(fits, cases)
    files = [
        __file__,
        checkpoint.__code__.co_filename,
        *(
            m.__file__
            for m in (
                coverage_controls,
                diagnosis_archive,
                diagnosis_controls,
                mechanism_controls,
                recovery_evidence,
                search_certificate,
                specification_contrast,
                specification_diagnosis,
            )
        ),
    ]
    plan = sealed_write(
        root / "plan.json",
        {
            "fits": lock and lock["artifact_sha256"],
            "runtime": _runtime(),
            "grid": [list(g) for g in recovery_evidence.GRID],
            "code": {Path(f).name: content_hash(Path(f).read_text()) for f in files},
            "training_only": True,
        },
    )
    key = plan["artifact_sha256"]
    controls = checkpoint(root, "controls", key, coverage_controls.simulate)
    results = {}
    for label, case in cases.items():
        r = _case(root, key, case, pools[label], label, previous, source)
        print(label, r["status"], r.get("statuses", ""), flush=True)
        results[label] = r
    return sealed_write(
        root / "results.json", {"plan": key, "controls": controls, "folds": results}
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    for k in ("fits", "source", "orion", "previous"):
        cli.add_argument("--" + k, type=Path)
    args = cli.parse_args()
    with _lock(args.root):
        print(run(**vars(args))["artifact_sha256"])
