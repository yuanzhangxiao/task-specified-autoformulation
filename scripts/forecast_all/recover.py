"""Continue numerical work without changing any specification judgement."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import candidate_fitting as fitting
from autoformalism.research import integrated_roster
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, pool, protected
from scripts.orion_signed import engine, joint

from . import graph, history


def group(reason: str, receipt: dict) -> str:
    """Use the recorded stage of a refusal, never the quality of its forecast."""
    if reason == "missing schedule evidence":
        blocked = receipt.get("blockers", {})
        return (
            "no input variation"
            if "unexcited" in blocked.values()
            else "missing matched pair"
        )
    status = receipt.get("joint_disposition", {}).get("status")
    if status == "structure_rejected":
        return "structure rejected"
    if status == "empirical_mismatch":
        return "training mismatch"
    if reason == "no_eligible_fit":
        return "unconfirmed fit"
    return reason


def _new(c: dict, rows: list[dict]) -> list[dict]:
    """Retain graph obligations when missing contrasts prevented construction."""
    screen = joint.integrated_specification.assess(c, rows)
    if (
        screen["status"] == "conflict"
        or screen["initialization"] not in joint.specification_revision.SHARED
    ):
        return []
    request = joint.joint_construction.requests(c, rows, screen)
    return pool.generate(request, rows, protected.POLICY["parents"])["candidates"]


def _train(c: dict, spec: dict, rows: list[dict], signed: bool) -> dict:
    """Run one original optimizer budget with its sign and coefficient controls."""
    if integrated_roster.forbidden_uses(c, spec):
        raise ValueError("Disallowed influence in diagnostic graph")
    budget = protected.POLICY["calls"]
    if signed:
        return engine.stage(c, spec, rows, budget)
    return fitting.fit_candidate(c, spec, rows, calls_per_start=budget, guarded=True)


def _score(pool_: list, rows: list[dict], history: list) -> dict | None:
    """Choose a trajectory on the fitting complement. Keep a failed replay on file."""
    selected = None
    best = None
    seen = set()
    for label, m in pool_:
        key = content_hash(m)
        if key in seen:
            continue
        seen.add(key)
        result = graph.assess(m, rows)
        history.append({"terminal": label, "id": key, **result})
        if result["nmse"] is not None:
            rank = bool(result["warnings"]), result["nmse"], len(m["parameters"]), label
            if best is None or rank < best:
                best = rank
                selected = {
                    "terminal": label,
                    "replay": result,
                    "model": m | {"steps": result["steps"]},
                }
    return selected


def continue_fit(
    root: Path,
    work: Path,
    prompt: str,
    rows: list[dict],
    frozen: dict,
    plan: str,
    saved: history.Saved,
) -> dict:
    """Return a diagnostic model or a documented need for the common reference."""
    info = {
        "cause": "issued",
        "new_calls": 0,
        "attempted": [],
        "assessments": [],
        "selected": None,
        "added_fixed_names": [],
        "blockers": {},
    }
    if frozen["route"] != "abstain":
        return info
    base, old = graph.first(work, frozen)
    if old["engine"] not in ("protected", "signed") or old["reason"] not in (
        "no_eligible_fit",
        "missing schedule evidence",
    ):
        return info | {
            "cause": old["reason"] if old["route"] == "abstain" else frozen["reason"]
        }
    signed = old["engine"] == "signed"
    receipt = sealed_read(base / "choice.json")
    if receipt["artifact_sha256"] != old["choice"]["fit_receipt"]:
        raise ValueError("Wrong fit receipt")
    _, c = joint.prose_reader.incumbent(prompt, rows)
    fresh = old["reason"] == "missing schedule evidence"
    if fresh:
        info["blockers"] = joint.fit_contrasts.opportunities(c, rows)["blockers"]
    info["cause"] = group(old["reason"], receipt | {"blockers": info["blockers"]})
    if fresh:
        specs = locks.stage(root, "new_graphs", plan, lambda: {"specs": _new(c, rows)})[
            "specs"
        ]
    else:
        specs = [spec for spec, _ in saved]
    scales = {
        name: max(
            float(np.std(np.concatenate([r["targets"][name] for r in rows]))), 1e-8
        )
        for name in sorted(c["targets"])
    }
    finals = []
    starts = []
    names = set()
    for index, spec in enumerate(specs):
        label = f"p{index:02d}"
        audit, added = graph.input_closure(c, spec, rows)
        runs = [] if fresh else list(saved[index][1])
        # A name check that failed before any simulation may be repeated
        # only with quantities that are present in the public static schema.
        blocked = (
            added
            and runs
            and all(not r["attempts"] for _, r in runs)
            and (runs[0][1]["decision"]["reasons"] == ["unknown_rhs_source"])
        )
        if blocked or fresh:
            names.update(added)
            key = content_hash([plan, label, audit, spec, signed])

            def fit_one(contract=audit, s=spec):
                return _train(contract, s, rows, signed)

            extra = locks.stage(root, "diagnostic_" + label, key, fit_one)
            runs.append(("additional", extra))
            info["new_calls"] += extra["search_calls"]
        for stage, out in runs:
            contract = audit if stage == "additional" else c
            accepted, other = graph.endpoints(contract, spec, rows, out)
            source = label + "/" + stage
            info["attempted"].append(
                {
                    "source": source,
                    "spec": content_hash(spec),
                    "numerical_agreement": out["numerical_agreement"],
                    "decision": out["decision"]["action"],
                    "reasons": out["decision"]["reasons"],
                    "nmse": out["nmse"],
                    "calls": out["search_calls"],
                    "raw_points": len(other),
                    "fixed": out["support"]["fixed"],
                }
            )
            for data, items, tag in [
                (finals, accepted, "terminal"),
                (starts, other, "raw"),
            ]:
                for j, (params, resolution) in enumerate(items):
                    model = {
                        "spec": spec,
                        "parameters": params,
                        "steps": resolution,
                        "scales": scales,
                        "domains": c["target_domains"],
                    }
                    data.append((f"{source}/{tag}{j}", model))
    info["added_fixed_names"] = sorted(names)
    if names and info["cause"] == "structure rejected":
        info["cause"] = "fixed covariate rejected"
    for candidate_list in (finals, starts):
        winner = _score(candidate_list, rows, info["assessments"])
        if winner:
            info["selected"] = winner
            break
    return info
