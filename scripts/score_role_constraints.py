"""Independent interpretation and trajectory checks after training selection."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import run_role_constraints as trial
from scripts import score_public_interpretation as prior


def _regression(plan: dict, results: dict, reference: Path) -> dict:
    """Require every previously evaluated parent and fit result to reproduce."""
    verified = {}
    for group in ("controls", "new"):
        path = reference / group
        old = sealed_read(path / "plan.json")
        records, decisions = trial.run._decision(path, old)
        if decisions | {"artifact_sha256": content_hash(decisions)} != sealed_read(
            path / "frozen.json"
        ):
            raise ValueError("Prior decisions differ")
        for key, job in old["jobs"].items():
            if plan["jobs"].get(key) != job or results.get(key) != records[key]:
                raise ValueError(f"Previously evaluated candidate changed: {key}")
        verified[group] = len(records)
    return verified


def _training(records: dict, jobs: dict, task: str) -> dict:
    """Separate initial failures from input failures and successful revisions."""
    keyed = {k: records[k] for k, job in jobs.items() if job["task"] == task}
    cases = list(keyed.values())
    barriers = Counter(prior._failures(c) for c in cases)
    accepted = barriers.pop(None, 0)
    actions = Counter(c["choice"] for c in cases if c["choice"])
    skipped = []
    for key, result in keyed.items():
        if result.get("finding", {}).get("status") != "covered" or result["attempts"]:
            continue
        checks = result["audit"]
        for name, evidence in checks["input_use"].items():
            if f"{name} single-event contrast unresolved" not in checks["reasons"]:
                continue
            edges = result["fit"]["effective_sources"]
            skipped.append(
                {
                    "candidate": key,
                    "training_nmse": checks["nmse"],
                    "driver": name,
                    "receiving": sorted(
                        y for y, sources in edges.items() if name in sources
                    ),
                    "target": evidence["comparison_target"],
                    "pairs": evidence["contrast"]["pairs"],
                    "reasons": checks["reasons"],
                }
            )
    return {
        "fits": len(cases),
        "qualified": accepted,
        "choices": dict(actions),
        "first_barriers": dict(barriers),
        "attempted_repair": sum(bool(c["attempts"]) for c in cases),
        "repairs": accepted - actions["parent"],
        "skipped": sorted(skipped, key=lambda c: (c["training_nmse"], c["candidate"])),
    }


def score(root: Path, reference: Path) -> dict:
    """An independent failure never triggers a switch to a different candidate."""
    with trial.run._lock(root):
        plan, records, frozen, rows = trial.verified(root)
        old = sealed_read(reference / "scores.json")
        if old["frozen"] != sealed_read(reference / "frozen.json")["artifact_sha256"]:
            raise ValueError("Old scores belong to a different training freeze")
        regression = _regression(plan, records, reference)
        archive = prior.prior._package(root, plan, records, frozen)
        settings = plan["settings"]
        tasks = {}
        for task, release in settings["releases"].items():
            previous = old["tasks"][task]
            packet = trial.run.base.PUBLIC / release
            item = tasks[task] = {
                "protected": previous["verified"],
                "label": previous["label"],
                "previous_interpretation": previous["audit"],
                "previous_reply": previous["reply"],
                "verified": False,
                "stage": "interpretation",
            }
            if previous["verified"] and task not in rows:
                raise ValueError("Previously successful interpretation lost")
            if task not in rows:
                item["detail"] = settings["abstentions"][task]["detail"]
                continue
            info = settings["inputs"][task]
            contract = info["contract"]
            item.update(
                stage="training",
                contract=contract,
                **_training(records, plan["jobs"], task),
            )
            if "interpretation" in info:
                item.update(
                    reply=info["interpretation"],
                    audit=prior.review.audit_reply(packet, info["interpretation"]),
                )
            leader = frozen["leaders"]["24"][task]
            if previous["verified"] and leader != previous["leader"]:
                raise ValueError("Earlier selection changed")
            if not leader:
                continue
            model = trial.run.selected(plan["jobs"][leader], records[leader])
            val = trial.run.base.events(packet, "val")
            result = prior._score(packet, contract, model, rows[task], val)
            verified = (
                result["profile"]["status"] == "verified"
                and not result["reasons"]
                and result["nmse"] is not None
            )
            if previous["verified"] and (
                not verified
                or previous["validation"] != content_hash(val)
                or any(previous["result"][k] != result[k] for k in ("curves", "nmse"))
            ):
                raise ValueError("Previous validation result changed")
            item.update(
                stage="selected",
                leader=leader,
                result=result,
                verified=verified,
                validation=content_hash(val),
                choice=records[leader]["choice"],
                inputs=model["audit"].get("input_use", {}),
                dependencies=model["fit"]["effective_sources"],
            )
        return sealed_write(
            root / "scores.json",
            {
                "training": frozen["artifact_sha256"],
                "archive": archive["artifact_sha256"],
                "previous": old["artifact_sha256"],
                "regression": regression,
                "scoring": {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in map(
                        Path,
                        [
                            __file__,
                            prior.__file__,
                            prior.review.__file__,
                            prior.prior.__file__,
                        ],
                    )
                },
                "tasks": tasks,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.ROOT)
    args = parser.parse_args()
    scores = score(args.root, prior.pilot.ROOT)
    print(scores["regression"])
    for task, item in scores["tasks"].items():
        print(
            task,
            item["stage"],
            item["verified"],
            item.get("qualified"),
            item.get("result", {}).get("nmse"),
        )
