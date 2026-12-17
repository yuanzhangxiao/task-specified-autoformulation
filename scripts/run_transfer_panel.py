"""Seal every synthetic training decision before computing new pulse responses."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import transfer_panel as panel
from autoformalism.research import transfer_panel_audit as audit
from autoformalism.research import transfer_panel_study as study
from autoformalism.staged_topology import content_hash
from scripts.run_public_cstr_discovery import checkpoint


def _plan():
    return {
        "policy": study.POLICY,
        "cases": panel.cases(),
        "runtime": _runtime(),
        "src": _source_identity(),
        "launcher": content_hash(Path(__file__).read_text()),
        "checkpoint": content_hash(
            Path(__file__).with_name("run_public_cstr_discovery.py").read_text()
        ),
    }


def _train(root, plan):
    results = {}
    for case in plan["cases"]:
        c, train = panel.train_case(case)
        pin = content_hash([plan, case, c, train])

        def save(key, fn, case=case, pin=pin):
            print(case, key, flush=True)
            return checkpoint(
                root / "training" / case, key, content_hash([pin, key]), fn
            )

        output = study.train_panel(c, train, save)
        row = sealed_write(
            root / "training" / case / "result.json",
            {"identity": pin, "contract": c, "result": output},
        )
        results[case] = row["artifact_sha256"]
    if _plan() != plan:
        raise ValueError("Training implementation changed")
    return sealed_write(
        root / "training.json",
        {
            "plan": content_hash(plan),
            "results": results,
            "promoted": False,
        },
    )


def _load(root, plan):
    """Require a complete set of locked decisions before any audit simulation."""
    lock = sealed_read(root / "training.json")
    if (
        lock["plan"] != content_hash(plan)
        or set(lock["results"]) != set(plan["cases"])
        or lock["promoted"] is not False
    ):
        raise ValueError("Incomplete or changed training manifest")
    records = {}
    for case in plan["cases"]:
        record = sealed_read(root / "training" / case / "result.json")
        c, t = panel.train_case(case)
        if (
            record["artifact_sha256"] != lock["results"][case]
            or record["identity"] != content_hash([plan, case, c, t])
            or record["contract"] != c
        ):
            raise ValueError("Changed training case")
        records[case] = record
    return lock["artifact_sha256"], records


def _audit(root, plan):
    locked, cases = _load(root, plan)
    results = {}
    for case, row in cases.items():
        data = panel.audit_case(case)
        groups = {}
        for route, model in row["result"]["routes"].items():
            for name, group in model.get("groups", {}).items():
                key = route + "/" + name
                scores = {}
                for label, rec in group.get("roster", {}).items():
                    pin = content_hash([locked, case, data, key, label, rec])
                    scores[label] = checkpoint(
                        root / "audit" / case,
                        pin,
                        pin,
                        partial(
                            audit.score, row["contract"], data, rec["spec"], rec["fit"]
                        ),
                    ) | {
                        "baseline": rec["baseline"],
                        "diagnostic_only": rec.get("diagnostic_only", False),
                    }
                groups[key] = scores
                print(case, key, len(scores), flush=True)
        results[case] = {"data": content_hash(data), "groups": groups}
    if _plan() != plan or _load(root, plan)[0] != locked:
        raise ValueError("Campaign changed during replay")
    return sealed_write(
        root / "audit.json",
        {
            "training": locked,
            "promoted": False,
            "cases": results,
        },
    )


def run(root: Path, stage: str) -> dict:
    """Training and read-only forecast assessment are separate operations."""
    with _lock(root):
        plan = _plan()
        if stage == "train":
            sealed_write(root / "plan.json", plan)
            return _train(root, plan)
        if stage != "audit" or sealed_read(root / "plan.json")[
            "artifact_sha256"
        ] != content_hash(plan):
            raise ValueError("Different experiment plan")
        return _audit(root, plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "audit"))
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.root, args.stage)["artifact_sha256"])
