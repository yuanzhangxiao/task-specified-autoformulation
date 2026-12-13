"""Train, revise and freeze a portfolio before independent evaluation."""

from __future__ import annotations

import argparse
import hashlib
import platform
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib.metadata import version
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import common_admission as gates
from autoformalism.research import common_construction as search
from autoformalism.research import common_input_revision as revision
from autoformalism.research import common_prompt, observed_intermediate
from autoformalism.research import input_contrast_revision as edits
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts import run_automatic_construction as base
from scripts import run_public_cstr_discovery as cache

ROOT = Path("output/common-construction-20261212-final")
SUITE_ROOT = Path("output/input-routes-20261212-final")
LIMITS = (12, 24)


def releases() -> dict[str, str]:
    """Enumerate the entire released directory. Keep four legacy display labels."""
    labels = {v: k for k, v in base.TASKS.items()}
    return {
        labels.get(d.name, d.name): d.name
        for d in sorted(base.PUBLIC.glob("phase_c_*"))
        if d.is_dir()
    }


def inputs(*, suite: bool = False) -> tuple[dict, dict]:
    """File identifiers select released text and observations only."""
    manifest, data, abstentions = {}, {}, {}
    tasks = releases() if suite else base.TASKS
    for task, release in tasks.items():
        packet = base.PUBLIC / release
        prompt = (packet / "proposer_prompt.txt").read_text()
        rows = base.events(packet, "train")
        receipt = {
            "prompt": content_hash(prompt),
            "training": content_hash(rows),
        }
        try:
            contract = common_prompt.interpret(prompt, rows)
        except ValueError as exc:
            if not suite:
                raise
            abstentions[task] = receipt | {"reason": str(exc)}
            continue
        data[task] = rows
        manifest[task] = receipt | {"contract": contract}
    return {
        "protocol": "common-input-routes-1" if suite else "common-construction-1",
        "abstentions": abstentions,
        "releases": tasks,
        "intermediate": suite,
        "inputs": manifest,
        "limits": list(LIMITS),
        "operators": search.OPERATIONS,
        "fit": base.BUDGET,
        "repair": edits.POLICY,
        "forms": list(edits.FORMS) + (["observed_intermediate"] if suite else []),
        "selection": "smallest passing edit per parent, rank by training NMSE",
        "source": _source_identity(),
        "launchers": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(base.__file__), Path(cache.__file__))
        },
        "runtime": {
            "python": platform.python_version(),
            **{p: version(p) for p in ("casadi", "scipy", "numpy")},
        },
    }, data


def _plan(root: Path, settings: dict, rows: dict) -> dict:
    menus, jobs = {}, {}
    for task, item in settings["inputs"].items():
        pool = cache.checkpoint(
            root / "proposals",
            task,
            content_hash([settings, task]),
            partial(
                search.generate, item["contract"], rows[task], max(settings["limits"])
            ),
        )
        menus[task] = {k: v for k, v in pool.items() if k != "shortlist"}
        for index, entry in enumerate(pool["shortlist"], 1):
            jobs[f"{task}-{index:02d}"] = entry | {"task": task, "index": index}
        print(task, len(pool["shortlist"]), "training candidates", flush=True)
    return sealed_write(
        root / "plan.json", {"settings": settings, "menus": menus, "jobs": jobs}
    )


def _compute(
    spec: dict,
    contract: dict,
    rows: list[dict],
    budget: dict,
    intermediate: bool = False,
) -> dict:
    """Fit a parent and try at most one round of data-supported edits."""
    fit = solver.fit_formula(spec["graph"], spec["formula"], rows, **budget)
    if (
        fit.pop("seconds") >= budget["wall_seconds"]
        or fit["starts_attempted"] != budget["starts"]
    ):
        raise RuntimeError("Parent fitting interrupted")
    initial = gates.assess(contract, spec, fit, rows)
    record = {"fit": fit, "initial": initial, "attempts": {}, "choice": None}
    if initial["reasons"]:
        return record
    audit = gates.finalize(spec, fit, contract, rows, initial)
    record["audit"] = audit
    if not audit["reasons"]:
        return record | {"choice": "parent"}
    parent = spec | {"formula": spec["formula"] | {"parameters": fit["parameters"]}}
    before = gates.replay(parent, fit, rows, "train", contract) | {
        "scales": fit["scales"]
    }
    finding = revision.nominate(parent, rows, replay=before)
    children = finding.pop("candidates")
    record["finding"] = finding
    ranking = []
    if intermediate and not children:
        trials = observed_intermediate.alternatives(
            parent, fit, rows, contract, finding, before
        )
        record["attempts"].update(trials)
        for name, trial in trials.items():
            if not trial["audit"]["reasons"]:
                ranking.append(
                    (
                        len(trial["spec"]["revision"]["free"]),
                        trial["audit"]["nmse"],
                        name,
                    )
                )
    for child in children:
        form = child["revision"]["form"]
        pre = search.preflight(contract, child, rows)
        candidate = {"status": "excluded"}
        verdict = {"reasons": pre["reasons"]}
        if not pre["reasons"]:
            candidate = edits.fit_edit(child, fit, finding["pairs"], rows)
            if candidate["status"] == "fitted":
                checked = edits.validate_edit(
                    contract, child, candidate, finding, before, rows
                )
                verdict = gates.finalize(child, candidate, contract, rows, checked)
            else:
                verdict = {"reasons": ["contrast optimization failed"]}
        record["attempts"][form] = {
            "spec": child,
            "fit": candidate,
            "preflight": pre,
            "audit": verdict,
        }
        if not verdict["reasons"]:
            ranking.append(
                (
                    len(child["revision"]["free"]),
                    verdict["targets"][finding["target"]]["error_sd"],
                    form,
                )
            )
    return record | {"choice": min(ranking)[-1] if ranking else None}


def _worker(args: tuple) -> None:
    root, key, job, upstream, contract, rows, budget, intermediate = args
    result = cache.checkpoint(
        root / "fits",
        key,
        upstream,
        partial(_compute, job["spec"], contract, rows, budget, intermediate),
    )
    print(
        key,
        result["initial"]["nmse"],
        result["choice"],
        result["initial"]["reasons"],
        flush=True,
    )


def selected(job: dict, result: dict) -> dict | None:
    """Resolve the single representative of this parent, if any."""
    choice = result["choice"]
    if choice is None:
        return None
    if choice == "parent":
        return {"fit": result["fit"], "spec": job["spec"], "audit": result["audit"]}
    return result["attempts"][choice]


def _decision(root: Path, plan: dict) -> tuple[dict, dict]:
    settings = plan["settings"]
    records, digests = {}, {}
    order = {k: [] for k in settings["inputs"]}
    for key, job in plan["jobs"].items():
        receipt = sealed_read(root / "fits" / f"{key}.json")
        if receipt["upstream"] != content_hash([plan["artifact_sha256"], key]):
            raise ValueError("Parent checkpoint differs")
        digests[key] = receipt["artifact_sha256"]
        result = records[key] = receipt["result"]
        fit = result["fit"]
        if (
            fit["budget"] != settings["fit"]
            or fit["runtime_versions"] != settings["runtime"]
            or fit["evaluations"] > fit["budget"]["max_evaluations"]
            or any(
                fit[k + "_sha256"] != content_hash(job["spec"][k])
                for k in ("formula", "graph")
            )
        ):
            raise ValueError("Fit differs from plan")
        choice = selected(job, result)
        if choice:
            if choice["audit"]["reasons"]:
                raise ValueError("Ineligible choice")
            order[job["task"]].append(
                (choice["audit"]["nmse"], len(choice["fit"]["parameters"]), key)
            )
    ranked = {
        str(limit): {
            task: [
                key
                for _, _, key in sorted(options)
                if plan["jobs"][key]["index"] <= limit
            ]
            for task, options in order.items()
        }
        for limit in settings["limits"]
    }
    controls = {}
    if settings.get("intermediate"):
        controls = {
            "without_intermediate": {
                task: next(
                    (
                        key
                        for key in order
                        if not records[key]["choice"].startswith("intermediate-")
                    ),
                    None,
                )
                for task, order in ranked[str(max(settings["limits"]))].items()
            },
            "conditional_parents": sorted(
                key
                for key, record in records.items()
                if any("proposal" in a for a in record["attempts"].values())
            ),
        }
    return records, {
        **controls,
        "plan": plan["artifact_sha256"],
        "receipts": digests,
        "ordered": ranked,
        "leaders": {
            cap: {task: ids[0] if ids else None for task, ids in tasks.items()}
            for cap, tasks in ranked.items()
        },
    }


def run(root: Path, workers: int = 1, *, suite: bool = False) -> dict:
    """Resume only matching proposals and complete parent families."""
    if workers not in range(1, 13):
        raise ValueError("Expected 1-12 workers")
    with _lock(root):
        settings, rows = inputs(suite=suite)
        frozen = root / "frozen.json"
        if frozen.exists():
            return verified(root, suite=suite)[2]
        plan = _plan(root, settings, rows)
        jobs = [
            (
                root,
                key,
                job,
                content_hash([plan["artifact_sha256"], key]),
                settings["inputs"][job["task"]]["contract"],
                rows[job["task"]],
                settings["fit"],
                settings["intermediate"],
            )
            for key, job in plan["jobs"].items()
            if not (root / "fits" / f"{key}.json").exists()
        ]
        if workers == 1:
            for args in jobs:
                _worker(args)
        elif jobs:
            with ProcessPoolExecutor(workers) as pool:
                list(pool.map(_worker, jobs))
        _, decision = _decision(root, plan)
        return sealed_write(frozen, decision)


def verified(root: Path, *, suite: bool = False) -> tuple[dict, dict, dict, dict]:
    """Reproduce every choice and check seals before validation."""
    frozen = sealed_read(root / "frozen.json")
    plan = sealed_read(root / "plan.json")
    settings, rows = inputs(suite=suite)
    if plan["settings"] != settings:
        raise ValueError("Training inputs or policy changed")
    records, decision = _decision(root, plan)
    if frozen != decision | {"artifact_sha256": content_hash(decision)}:
        raise ValueError("Frozen decision differs")
    return plan, records, frozen, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument(
        "--suite",
        action="store_true",
        help="Try all development prompts with observed intermediate revision",
    )
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    root = args.root or (SUITE_ROOT if args.suite else ROOT)
    print(run(root, args.workers, suite=args.suite)["leaders"])
