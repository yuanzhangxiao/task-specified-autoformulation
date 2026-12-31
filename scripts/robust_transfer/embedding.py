"""Can the larger graph reproduce a selected deletion? Training replay only."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from scripts.discovery_llm import protocol as p
from scripts.feedback_paths import integrate
from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import inputs

from . import backup, models, solver, study, surgery

PLAN = ids.PROJECT / "docs/PHASE_C_ROBUST_TRANSFER_EMBEDDING.md"
PIN = "575b31bb83afeac43987c25df95943cb4dcefa6d39d4a32f5ed8eb084af07b60"
TOL = 1e-10


def lift(problem, base: surgery.Seed, reduced: surgery.Seed):
    """Return a bounded point that projects exactly back to the reduced graph."""
    t = problem.data
    cut = reduced.cut
    if not cut or (cut["process"] is None) == (cut["latent"] is None) or base.cut:
        raise ValueError("Expected exactly one deletion")
    large = models.build(t.brief, base.model, base.addition)
    keep = cut["keep"]
    survivors = [i for i, state in enumerate(large.states) if state != cut["latent"]]
    copied = [*keep]
    copied.extend(large.widths[i] for i in keep if i in large.widths)
    copied.extend(large.initials[i] for i in survivors if i in large.initials)
    if base.addition is not None:
        copied.append(large.count - 1)
    if len(copied) != len(set(copied)) or len(copied) != len(reduced.theta):
        raise ValueError("Ambiguous coefficient transport")
    theta = list(base.theta)
    for i in range(len(large.model.flows)):
        if i not in keep:
            theta[i] = 0.0
    for idx, value in zip(copied, reduced.theta, strict=True):
        theta[idx] = value
    lifted = replace(base, theta=theta)
    if (
        surgery.retarget(problem, lifted, drop=cut["process"], latent=cut["latent"])
        != reduced
    ):
        raise ValueError("Different reduced equation after round trip")
    return lifted, copied, survivors


def compare(t, large, small, positions, result):
    """Verify fixed numerical points on both meshes. No new training or search."""

    def point(spec):
        f = models.build(t.brief, spec.model, spec.addition)
        v = models.allowed(t, f, spec.theta, spec.addition is not None)
        return f, v, solver.simulate(t, f, v)

    left, lv, full = point(large)
    right, rv, child = point(small)
    if child != result or result["issues"]:
        raise ValueError("Changed compact training record")
    if "loss" not in full:
        return {"status": "numerical_failure", "issues": full["issues"]}
    errors = []
    for factor in (integrate.CHECK, integrate.FINE):
        big, _ = integrate.Integrator(left, t.data.mesh, factor).run(lv)
        little, _ = integrate.Integrator(right, t.data.mesh, factor).run(rv)
        if big[positions].shape != little.shape:
            raise ValueError("Different retained state layout")
        gap = np.abs(big[positions] - little) / np.maximum(1.0, np.abs(little))
        if not np.isfinite(gap).all():
            raise ValueError("Nonfinite replay")
        errors.append(float(np.max(gap)))
    loss = abs(full["loss"] - child["loss"]) / max(1.0, child["loss"])
    matched = max(*errors, loss) <= TOL
    return {
        "status": "equal" if matched else "discrepancy",
        "issues": full["issues"],
        "training_nmse": full["loss"],
        "loss_error": loss,
        "state_errors": errors,
    }


def inspect(problem, panel, compact, direct):
    """Compare the initial larger family with the direct policy's actual decision."""
    arm = panel["arms"]
    started = arm["direct"]["attempts"][0]
    if started != arm["compact"]["attempts"][0]:
        raise ValueError("Unmatched starting graph")
    slot = arm["compact"]["slot"]
    row = panel["slots"][slot]
    if not row["admissible"] or row != compact or row["source"] != "graph_reduction":
        raise ValueError("Not a selected deletion")
    base = surgery.Seed(**panel["slots"][started]["seed"])
    small = replace(surgery.Seed(**row["seed"]), theta=row["result"]["theta"])
    if (small.model, small.addition) != (row["model"], row["addition"]):
        raise ValueError("Different selected equation")
    full, copied, survivors = lift(problem, base, small)
    comparable = (direct["model"], direct["addition"]) == (full.model, full.addition)
    if comparable:
        winner = [direct["result"]["theta"][i] for i in copied]
        changed = sum(a != b for a, b in zip(small.theta, winner, strict=True))
    else:
        changed = None
    return {
        "kind": "state" if small.cut["latent"] else "process",
        "disabled": [
            i for i in range(len(full.model["flows"])) if i not in small.cut["keep"]
        ],
        "matches_direct": comparable,
        "surviving": len(copied),
        "changed": changed,
        "direct_nmse": direct["result"]["loss"],
        "check": compare(problem.data, full, small, survivors, row["result"]),
    }


def record(job, root, lock):
    folder = root / "fits" / job.name
    summary = p.load(folder / "result.json", lock["result"])
    panel = summary["panel"]
    if panel["status"] != "eligible":
        return None
    slot = panel["arms"]["compact"]["slot"]
    if slot is None or panel["slots"][slot]["source"] != "graph_reduction":
        return None

    def chosen(name):
        key = f"{name}.s{job.rep}"
        row = p.load(folder / "models" / (name + ".json"), lock["models"][key])
        if (
            row["arm"] != key
            or row["inputs"] != job.commitment
            or row["result"] != lock["result"]
            or backup.name(row["selected"]) != lock["primary"][key]
        ):
            raise ValueError("Different primary model")
        return row["selected"]

    problem = inputs.load(job.packet, job.request)
    return inspect(problem, panel, chosen("compact"), chosen("direct"))


def run(
    panel: Path, reference: Path, protected: Path, root: Path, pin: str, *, verify=False
):
    if ids.sha(PLAN) != PIN:
        raise ValueError("Changed protocol")
    lock, _, _, jobs = study.load_lock(panel, reference, protected, root, pin)
    dest = root / "analysis/embedding"
    origin = p.save(
        dest / "origin.json",
        {"training": pin, "protocol": PIN, "source": ids.sha(Path(__file__))},
        verify=verify,
    )
    rows = {}
    for j in sorted(jobs, key=lambda j: j.name, reverse=verify):
        if j.rep is None:
            continue
        file = dest / j.name / "replay.json"
        if verify or not file.exists():
            item = record(j, root, lock["jobs"][j.name])
            p.save(
                file, {"origin": origin, "job": j.name, "result": item}, verify=verify
            )
        entry = p.load(file)
        if entry["job"] != j.name or entry["origin"] != origin:
            raise ValueError("Mismatched checkpoint")
        if entry["result"] is not None:
            rows[j.name] = entry["result"]
    counts = Counter()
    for row in rows.values():
        check = row["check"]
        counts.update([row["kind"], check["status"]])
        counts["matches_direct"] += row["matches_direct"]
        counts["eligible_replay"] += int(
            check["status"] == "equal" and not check["issues"]
        )
    tag = p.save(
        dest / "summary.json",
        {"origin": origin, "counts": dict(counts), "rows": rows},
        verify=verify,
    )
    return {"audit": tag, "counts": dict(counts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("panel", "reference", "protected", "root"):
        parser.add_argument(name, type=Path)
    parser.add_argument("pin")
    parser.add_argument("--verify", action="store_true")
    print(json.dumps(run(**vars(parser.parse_args())), sort_keys=True))


if __name__ == "__main__":
    main()
