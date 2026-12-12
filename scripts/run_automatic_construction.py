"""Construct, screen and fit models from public development tasks. Training only."""

from __future__ import annotations

import argparse
import hashlib
import platform
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import (
    discovery_checks as checks,
)
from autoformalism.research import (
    discovery_scalar,
    discovery_systems,
    discovery_transfers,
)
from autoformalism.research.fitted_direction_audit import load_direction_rules
from autoformalism.research.pathway_public_contract import load_pathway_contract
from autoformalism.research.trajectory_function_fitting import _rows, fit_formula
from autoformalism.staged_topology import content_hash

ROOT = Path("output/automatic-construction-20261212")
PUBLIC = Path("artifacts/phase-c-development-final-v2/public")
REACTOR = "phase_c_cstr_controlled_reactor_mechanism_canonical_named_"
TASKS = {
    "t2-easy": "phase_c_dalla_man_t2_canonical_named_easy_rates_v1",
    "cstr-easy": REACTOR + "easy_reset_v1",
    "cstr-hard": REACTOR + "hard_reset_v1",
    "basin": "phase_c_detention_coupled_noise0_v1",
}
LIMIT = 12
BUDGET = {"seed": 100, "starts": 2, "max_evaluations": 1000, "wall_seconds": 600.0}


def events(packet: Path, split: str) -> list[dict]:
    """Refuse non-development partitions and validate all event IDs."""
    if split not in ("train", "val"):
        raise ValueError("Unknown split")
    data = read_seal(packet / f"{split}.json")
    if data["name"] != split:
        raise ValueError("Incorrect public split")
    rows = data["rows"]
    for row in rows:
        row["inputs"] = row.pop("external_inputs")
        row["covariates"] = row.pop("fixed_covariates")
    _rows(rows, split)
    return sorted(rows, key=lambda r: r["trajectory_id"])


def _contract(packet: Path, prompt: str) -> dict:
    """Route by the public measurement layout, without a model identifier."""
    spec = read_seal(packet / "specification.json")
    if (
        spec["benchmark_id"] != packet.name
        or spec["public_prompt"].strip() != prompt.strip()
        or spec["test_released"] is not False
        or spec["input_contract"] != "continuous-rates-1"
    ):
        raise ValueError("Public release does not match prompt")
    if spec["fixed_covariates"]:
        return spec | {
            "mode": "transfer",
            "target_domains": dict.fromkeys(spec["targets"], "nonnegative"),
        }
    release = packet.name.removesuffix("_rates_v1").removesuffix("_reset_v1")
    contract = load_pathway_contract(packet, release.replace("phase_c_", "phase_b_", 1))
    return contract | {
        "mode": "scalar" if len(spec["targets"]) == 1 else "system",
        "directions": load_direction_rules(contract),
    }


def _inputs():
    manifest, rows, prompts = {}, {}, {}
    for task, release in TASKS.items():
        packet = PUBLIC / release
        prompts[task] = (packet / "proposer_prompt.txt").read_text()
        contract = _contract(packet, prompts[task])
        rows[task] = events(packet, "train")
        manifest[task] = {
            "contract": contract,
            "prompt": content_hash(prompts[task]),
            "training": content_hash(rows[task]),
        }
    settings = {
        "protocol": "public-automatic-construction-1",
        "inputs": manifest,
        "limit": LIMIT,
        "budget": BUDGET,
        "mean_limit": checks.MEAN_LIMIT,
        "pointwise_diagnostic_sd": checks.POINTWISE,
        "selection": "passing fits by post-t0 training NMSE, coefficient count and ID",
        "sources": _source_identity(),
        "launcher": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "runtime": {
            "python": platform.python_version(),
            **{p: version(p) for p in ("casadi", "scipy", "numpy")},
        },
    }
    return settings, rows, prompts


def construct(contract: dict, prompt: str, train: list[dict], limit: int) -> list[dict]:
    """No archived model, coefficient vector or reference threshold enters here."""
    mode = contract["mode"]
    if mode == "system":
        return discovery_systems.generate(contract, train, limit)
    if mode == "transfer":
        return discovery_transfers.generate(prompt, train, limit)
    if mode == "scalar":
        return discovery_scalar.generate(prompt, train, limit)
    raise ValueError("Unsupported measurement layout")


def _plan(settings, rows, prompts):
    candidates = {}
    for task, entry in settings["inputs"].items():
        contract = entry["contract"]
        pool = construct(contract, prompts[task], rows[task], settings["limit"])
        if len(pool) > settings["limit"]:
            raise ValueError("Constructor exceeded its registered budget")
        for i, spec in enumerate(pool):
            key = f"{task}-{i + 1:02d}"
            pre = checks.preflight(contract, spec, rows[task])
            candidates[key] = {"task": task, "spec": spec, "preflight": pre}
        print(task, len(pool), "nominees", flush=True)
    return {"settings": settings, "candidates": candidates}


def _fit(args: tuple) -> str:
    key, job, path, identity, budget, contract, rows = args
    spec = job["spec"]
    fit = fit_formula(spec["graph"], spec["formula"], rows, **budget)
    if (
        fit.pop("seconds") >= budget["wall_seconds"]
        or fit["starts_attempted"] != budget["starts"]
    ):
        raise RuntimeError(f"Interrupted fit for {key}")
    audit = (
        checks.training_checks(contract, spec, fit, rows)
        if fit["status"] == "fitted"
        else {"reasons": [fit["status"]], "nmse": None, "features": {}}
    )
    sealed_write(path, {"identity": identity, "fit": fit, "audit": audit})
    return f"{key} {audit['nmse']} {audit['reasons']}"


def _jobs(root, plan, rows):
    for key, job in plan["candidates"].items():
        if job["preflight"]["reasons"]:
            continue
        task = job["task"]
        path = root / "fits" / f"{key}.json"
        identity = content_hash([plan["artifact_sha256"], key])
        yield (
            key,
            job,
            path,
            identity,
            plan["settings"]["budget"],
            plan["settings"]["inputs"][task]["contract"],
            rows[task],
        )


def _results(root, plan, rows):
    """Verify identities, then lock a choice using only complete training receipts."""
    receipts = {}
    ranking = {t: [] for t in plan["settings"]["inputs"]}
    for key, job, path, identity, budget, _, _ in _jobs(root, plan, rows):
        result = sealed_read(path)
        fit = result["fit"]
        if (
            result["identity"] != identity
            or fit["budget"] != budget
            or fit["starts_attempted"] != budget["starts"]
            or fit["runtime_versions"] != plan["settings"]["runtime"]
            or fit["evaluations"] > budget["max_evaluations"]
            or any(
                fit[f"{k}_sha256"] != content_hash(job["spec"][k])
                for k in ("graph", "formula")
            )
        ):
            raise ValueError(f"Fit identity differs for {key}")
        receipts[key] = result
        if not result["audit"]["reasons"]:
            ranking[job["task"]].append(
                (result["audit"]["nmse"], len(fit["parameters"]), key)
            )
    frozen = {
        "plan": plan["artifact_sha256"],
        "fits": {k: r["artifact_sha256"] for k, r in receipts.items()},
        "leaders": {t: min(r)[2] if r else None for t, r in ranking.items()},
    }
    return receipts, frozen


def run(root: Path, workers: int = 1) -> dict:
    """Resume only matching completed fits. Regenerate interrupted fits in full."""
    if not 1 <= workers <= 12:
        raise ValueError("Expected 1 to 12 workers")
    with _lock(root):
        settings, rows, prompts = _inputs()
        path = root / "plan.json"
        if path.exists():
            plan = sealed_read(path)
            if plan["settings"] != settings:
                raise ValueError("Construction inputs changed")
        else:
            plan = sealed_write(path, _plan(settings, rows, prompts))
        jobs = [a for a in _jobs(root, plan, rows) if not a[2].exists()]
        if jobs and (root / "frozen.json").exists():
            raise ValueError("Missing frozen receipts")
        if workers == 1:
            for job in jobs:
                print(_fit(job), flush=True)
        elif jobs:
            with ProcessPoolExecutor(workers) as pool:
                for line in pool.map(_fit, jobs):
                    print(line, flush=True)
        _, frozen = _results(root, plan, rows)
        return sealed_write(root / "frozen.json", frozen)


def verified(root: Path) -> tuple:
    """Require the completed freeze and reproduce the training-only ranking."""
    frozen = sealed_read(root / "frozen.json")
    plan = sealed_read(root / "plan.json")
    settings, rows, _ = _inputs()
    if plan["settings"] != settings:
        raise ValueError("Construction inputs changed")
    receipts, expected = _results(root, plan, rows)
    if expected != {k: v for k, v in frozen.items() if k != "artifact_sha256"}:
        raise ValueError("Frozen fit receipts or selection changed")
    return plan, receipts, frozen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(run(args.root, args.workers)["leaders"])
