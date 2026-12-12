"""Fit sealed construction panels and freeze all decisions before omitted replay."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import discovery_checks as checks
from autoformalism.research.staged_fitting import fit_candidate
from autoformalism.staged_topology import content_hash
from scripts import run_automatic_construction as construction
from scripts.export_construction_folds import partition
from scripts.run_public_cstr_discovery import checkpoint

PANELS = construction.ROOT / "fitting-panels"
ROOT = Path("output/staged-fitting-verified-20261212")
SETTINGS = {"seed": 100, "calls_per_start": 500, "audit_missing": True}


def _identity() -> dict:
    """Pin the numerical modules without depending on unrelated ongoing work."""
    sources = [
        "scripts/run_staged_fitting.py",
        "scripts/run_public_cstr_discovery.py",
        "scripts/run_automatic_construction.py",
        "scripts/export_construction_folds.py",
        "configs/t2_insulin_undershoot_v1.json",
    ]
    for sub in (
        "research/staged_fitting",
        "research/staged_fit_search",
        "research/fitting_input_support",
        "research/fitting_features",
        "research/trajectory_function_fitting",
        "research/discovery_checks",
        "research/staged_fitted_direction",
        "research/fitted_direction_audit",
        "research/trajectory_basin_balance",
        "research/freeze_contract",
        "research/pathway_family_screen",
        "research/preproposal_observed_gate",
        "research/pathway_freeze_candidates",
        "research/public_freeze_policy",
        "fitting/casadi_initializer",
        "fitting/confidence_checks",
        "expressions/parser",
        "search/requirement_feedback",
        "search/topology_compatibility",
        "benchmarks/audited_release",
        "rebuttal/prefit_replay",
    ):
        sources.append(f"src/autoformalism/{sub}.py")
    return {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in sources}


def inputs(folder: Path) -> tuple:
    """Verify all fit-only requests, including empty panels and partition membership."""
    manifest = sealed_read(folder / "manifest.json")
    if (
        manifest["protocol"] != "training-subset-construction-1"
        or manifest["optimizer_fits"]
    ):
        raise ValueError("Expected unfit construction panels")
    panels, tasks, omitted, contracts = {}, {}, {}, {}
    for task, release in construction.TASKS.items():
        packet = construction.PUBLIC / release
        rows = construction.events(packet, "train")
        tasks[task] = rows
        prompt = (packet / "proposer_prompt.txt").read_text()
        contract = construction._contract(packet, prompt)
        required = contract.get("required_inputs", [])
        if "Use these supplied inputs in continuous-time equations" in prompt:
            required = contract["external_inputs"]
        contracts[task] = contract | {"required_inputs": required}
        for group, ids in partition(task, rows).items():
            key = f"{task}-{group}"
            row = manifest["panels"][key]
            panel = sealed_read(folder / f"{key}.json")
            subset = [r for r in rows if r["trajectory_id"] not in ids]
            if (
                row["sha256"] != panel["artifact_sha256"]
                or row["omitted_ids"] != ids
                or panel["task"] != task
                or panel["contract"] != contract
                or row["nominees"] != len(panel["candidates"])
                or row["admitted"]
                != sum(not c["preflight"]["reasons"] for c in panel["candidates"])
                or panel["fit_ids"] != [r["trajectory_id"] for r in subset]
                or panel["fit_data_sha256"] != content_hash(subset)
                or any(
                    item["id"] != f"{key}-{i:02d}"
                    for i, item in enumerate(panel["candidates"], 1)
                )
            ):
                raise ValueError(f"Fitting panel differs for {key}")
            panels[key] = panel
            omitted[key] = ids
    if panels.keys() != manifest["panels"].keys():
        raise ValueError("Unexpected panels")
    plan = {
        "protocol": "staged-fitting-comparison-2",
        "panels": manifest["artifact_sha256"],
        "contracts": contracts,
        "training": {k: content_hash(r) for k, r in tasks.items()},
        "omitted": omitted,
        "settings": SETTINGS,
        "runtime": _runtime(),
        "code": _identity(),
    }
    return plan, panels, tasks


def _jobs(root, plan, panels, tasks):
    for panel in panels.values():
        train = [
            r for r in tasks[panel["task"]] if r["trajectory_id"] in panel["fit_ids"]
        ]
        contract = plan["contracts"][panel["task"]]
        for item in panel["candidates"]:
            yield root, plan["artifact_sha256"], contract, item, train, plan["settings"]


def _fit(job: tuple) -> tuple:
    root, digest, contract, item, train, settings = job
    key = item["id"]
    result = checkpoint(
        root / "fits",
        key,
        content_hash([digest, key]),
        partial(fit_candidate, contract, item["spec"], train, **settings),
    )
    if result["preflight"] != item["preflight"]:
        raise ValueError(f"Preflight changed for {key}")
    return key, sealed_read(root / "fits" / f"{key}.json")["artifact_sha256"]


def _predict(contract, spec, result, held):
    """Keep all finite diagnostic forecasts, with eligibility explicitly separate."""
    scores = {}
    for policy, arm in result["arms"].items():
        if arm["fit"] is None:
            scores[policy] = {"reasons": ["no fitting endpoint"]}
            continue
        fit = arm["fit"]
        replay = checks.replay(spec, fit, held, "train", contract)
        events = {}
        if not replay["reasons"]:
            for c in replay["curves"]:
                nmse, channels = checks.error([c], fit["scales"])
                events[c["trajectory_id"]] = {"nmse": nmse, "per_target": channels}
        scores[policy] = {
            "admitted_on_fit": arm["eligible"],
            "reasons": replay["reasons"],
            "nmse": replay["nmse"],
            "per_target": replay["per_target"],
            "events": events,
            "curves": replay["curves"],
        }
    return scores


def _assess(root, plan, panels, tasks, frozen):
    summary = {}
    for key, panel in panels.items():
        ids = plan["omitted"][key]
        held = [r for r in tasks[panel["task"]] if r["trajectory_id"] in ids]
        entries = {}
        for item in panel["candidates"]:
            name = item["id"]
            receipt = sealed_read(root / "fits" / f"{name}.json")
            if receipt["artifact_sha256"] != frozen["fits"][name]:
                raise ValueError("Changed fit")
            result = receipt["result"]
            if set(ids) & set(result["fit_ids"]):
                raise ValueError("Omitted event used in fitting")
            scores = checkpoint(
                root / "assessment",
                name,
                content_hash([frozen["artifact_sha256"], name]),
                partial(
                    _predict,
                    plan["contracts"][panel["task"]],
                    item["spec"],
                    result,
                    held,
                ),
            )
            entries[name] = {
                "decision": result["decision"],
                "scores": {
                    k: {n: x for n, x in s.items() if n != "curves"}
                    for k, s in scores.items()
                },
            }
        summary[key] = {"omitted": ids, "candidates": entries}
    return sealed_write(
        root / "summary.json", {"frozen": frozen["artifact_sha256"], "results": summary}
    )


def run(root: Path, folder: Path = PANELS, workers: int = 1) -> dict:
    """Checkpoint per candidate, binding decisions before any held-event forecast."""
    if not 1 <= workers <= 12:
        raise ValueError("Expected 1 to 12 workers")
    with _lock(root):
        setup, panels, tasks = inputs(folder)
        plan = sealed_write(root / "plan.json", setup)
        jobs = list(_jobs(root, plan, panels, tasks))
        if (root / "frozen.json").exists() and any(
            not (root / "fits" / f"{job[3]['id']}.json").exists() for job in jobs
        ):
            raise ValueError("Missing frozen fit")
        if workers > 1:
            with ProcessPoolExecutor(workers) as pool:
                fits = dict(pool.map(_fit, jobs))
        else:
            fits = dict(map(_fit, jobs))
        if len(fits) != len(jobs) or plan["code"] != _identity():
            raise ValueError("Duplicate fit or numerical source changed")
        frozen = sealed_write(
            root / "frozen.json", {"plan": plan["artifact_sha256"], "fits": fits}
        )
        print(f"Frozen {len(fits)} candidates on {len(panels)} panels", flush=True)
        return _assess(root, plan, panels, tasks, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--panels", type=Path, default=PANELS)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(run(args.root, args.panels, args.workers)["artifact_sha256"])
