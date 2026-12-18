"""Apply the registered no-regression criteria and total the sealed cost ledger."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import run_matched_revisions as study


def reasons(case: dict, reference: str) -> list[str]:
    """Compare issued forecasts without masking losses via coverage changes."""
    a, b = (case["arms"][arm] for arm in (reference, "revision"))
    pair = case["paired"]["revision_minus_" + reference]
    lost = []
    if pair["lost"] or pair["gained"] or b["failed"]:
        lost.append("coverage_or_failure")
    if any(
        f["review"] != "verified"
        for f in b["folds"].values()
        if f["route"] != "abstain"
    ):
        lost.append("mechanism")
    if pair["paired"] and pair["mean_delta_nmse"] > 0:
        lost.append("mean")
    if (
        pair["paired"]
        and b["decision"]["issued"]["worst_nmse"]
        > a["decision"]["issued"]["worst_nmse"]
    ):
        lost.append("worst")
    if b["excursion_misses"] > a["excursion_misses"]:
        lost.append("more_events_with_missed_extrema")
    for k, delta in pair.get("per_target_delta_nmse", {}).items():
        if delta > 0:
            lost.append("target/" + k)
        for kind in ("peak", "dip"):
            if (
                b["issued_landmarks"][k][kind]["missing"]
                > a["issued_landmarks"][k][kind]["missing"]
            ):
                lost.append(f"more_missing/{k}/{kind}")
    return lost


def ledger(root: Path, plan: dict, lock: dict) -> dict:
    """Keep historic solver calls and actual post-lock batch counts distinct."""
    common, control, revision = Counter(), Counter(), Counter()
    usage = {}
    for label, digest in lock["choices"].items():
        d = sealed_read(root / label / "decision.json")
        times = sealed_read(root / label / "times.json")
        if (
            d["artifact_sha256"] != digest
            or times["choice"] != digest
            or d["plan"] != plan["artifact_sha256"]
            or d["label"] != label
        ):
            raise ValueError("Cost record does not match decision")
        common.update(d["work"])
        if d["route"] != "warning":
            if any(r["changed"] for r in d["arms"].values()):
                raise ValueError("Unauthorized revision")
            continue
        cap = plan["policy"]["budget"]
        c = d["control_work"] | {"cpu": times.get("control_cpu", times["total_cpu"])}
        r = d["total_work"] | {"cpu": times["total_cpu"]}
        if not 0 <= c["batches"] <= r["batches"] <= cap["batches"] or (
            r["cpu"] > cap["seconds"] and d["status"] != "process_cpu_limit"
        ):
            raise ValueError("Work exceeds ceiling")
        control.update(c)
        revision.update(r)
        usage[label] = {
            "control": c,
            "revision": r,
            "status": d["status"],
            "control_changed": d["arms"]["control"]["changed"],
            "revision_changed": d["arms"]["revision"]["changed"],
        }
    return {
        "common": dict(common),
        "control": dict(control),
        "revision": dict(revision),
        "labels": usage,
    }


def report(root: Path, scores: Path) -> dict:
    plan = sealed_read(root / "plan.json")
    lock = sealed_read(root / "locked.json")
    evaluation = sealed_read(scores / "plan.json")
    result = sealed_read(scores / "summary.json")
    if (
        plan["policy"] != study.POLICY
        or lock["plan"] != plan["artifact_sha256"]
        or lock["choices"].keys() != plan["labels"].keys()
        or evaluation["lock"] != lock["artifact_sha256"]
        or result["evaluation"] != evaluation["artifact_sha256"]
        or set(result["cases"]) != set(study.run_joint_rehearsal.TASKS)
    ):
        raise ValueError("Unverified matched experiment")
    issues = {
        task: {ref: reasons(case, ref) for ref in ("baseline", "control")}
        for task, case in result["cases"].items()
    }
    return sealed_write(
        scores / "comparison.json",
        {
            "summary": result["artifact_sha256"],
            "implementation": content_hash(Path(__file__).read_text()),
            "issues": issues,
            "no_regression": not any(
                err for r in issues.values() for err in r.values()
            ),
            "work": ledger(root, plan, lock),
            "change_locked_decision": False,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "scores"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    print(report(args.root, args.scores)["issues"])
