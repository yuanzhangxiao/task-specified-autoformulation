"""From a public prompt and training file to a decision on omitted inputs."""

from __future__ import annotations

import argparse
import hashlib
import platform
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import discovery_checks as checks
from autoformalism.research import discovery_systems
from autoformalism.research import input_contrast_revision as edits
from autoformalism.research.prompt_only_contract import parse_contract
from autoformalism.staged_topology import content_hash
from scripts import run_automatic_construction as base

ROOT = Path("output/prompt-input-revision-20261212")
PACKET = base.PUBLIC / base.TASKS["t2-easy"]


def _settings(packet: Path) -> tuple[dict, list[dict]]:
    prompt = (packet / "proposer_prompt.txt").read_text()
    rows = base.events(packet, "train")
    if any(row["covariates"] for row in rows):
        raise ValueError("Unsupported fixed covariates")
    roles = {
        k: sorted(rows[0][k if k != "external_inputs" else "inputs"])
        for k in ("targets", "external_inputs", "auxiliaries")
    }
    contract = parse_contract(prompt, roles)
    return {
        "protocol": "prompt-input-revision-1",
        "inputs": {
            "system": {
                "contract": contract,
                "prompt": content_hash(prompt),
                "training": content_hash(rows),
            }
        },
        "budget": base.BUDGET,
        "limit": base.LIMIT,
        "forms": list(edits.FORMS),
        "policy": edits.POLICY,
        "decision": "Best qualifying parent by training NMSE, then fewest extra "
        "parameters, then lowest paired error, then ID. Otherwise abstain.",
        "source": _source_identity(),
        "launchers": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(base.__file__))
        },
        "runtime": {
            "python": platform.python_version(),
            **{p: version(p) for p in ("casadi", "scipy", "numpy")},
        },
    }, rows


def _plan(settings: dict, train: list[dict]) -> dict:
    contract = settings["inputs"]["system"]["contract"]
    pool = discovery_systems.generate(contract, train, settings["limit"])
    return {
        "settings": settings,
        "candidates": {
            f"parent-{i:02d}": {
                "task": "system",
                "spec": spec,
                "preflight": checks.preflight(contract, spec, train),
            }
            for i, spec in enumerate(pool, 1)
        },
    }


def _revision(args: tuple) -> str:
    key, path, identity, contract, train, spec, fit, finding, parent, form = args
    names = set(contract["descriptions"])
    child = edits.edit(spec, fit, finding, form, names)
    pre = checks.preflight(contract, child, train)
    revised = {"status": "excluded"}
    audit = {"reasons": pre["reasons"]}
    if not pre["reasons"]:
        revised = edits.fit_edit(child, fit, finding["pairs"], train)
        if revised["status"] == "fitted":
            audit = edits.validate_edit(
                contract, child, revised, finding, parent, train
            )
        else:
            audit = {"reasons": ["failed contrast optimization"]}
    sealed_write(
        path,
        {
            "identity": identity,
            "spec": child,
            "fit": revised,
            "preflight": pre,
            "audit": audit,
        },
    )
    return f"{key} {audit['reasons']}"


def _revision_jobs(root, plan, receipts, train, findings):
    contract = plan["settings"]["inputs"]["system"]["contract"]
    for key, r in sorted(receipts.items()):
        if r["audit"]["reasons"]:
            continue
        fit = r["fit"]
        spec = plan["candidates"][key]["spec"]
        parent = checks.replay(spec, fit, train, "train", contract) | {
            "scales": fit["scales"]
        }
        if parent["reasons"] or parent["nmse"] != r["audit"]["nmse"]:
            raise ValueError("Parent replay differs")
        finding = edits.diagnose(contract, train, parent, r["audit"])
        findings[key] = finding
        if finding["status"] == "revise":
            for form in edits.FORMS:
                name = key + "-" + form
                identity = content_hash([r["artifact_sha256"], finding, form])
                path = root / "edits" / f"{name}.json"
                yield (
                    name,
                    path,
                    identity,
                    contract,
                    train,
                    spec,
                    fit,
                    finding,
                    parent,
                    form,
                )


def _complete(root: Path, jobs: list, worker, workers: int) -> None:
    pending = [job for job in jobs if not job[1].exists()]
    if not pending:
        return
    if (root / "frozen.json").exists():
        raise ValueError("Missing frozen receipt")
    if workers == 1:
        for job in pending:
            print(worker(job), flush=True)
    else:
        with ProcessPoolExecutor(workers) as pool:
            for line in pool.map(worker, pending):
                print(line, flush=True)


def _decision(plan, receipts, first, jobs, findings):
    revisions, ranking = {}, []
    for key, finding in findings.items():
        if finding["status"] == "covered":
            ranking.append((receipts[key]["audit"]["nmse"], 0, 0, key))
    for name, path, identity, _, _, _, _, finding, _, form in jobs:
        r = sealed_read(path)
        if r["identity"] != identity or r["spec"]["revision"]["form"] != form:
            raise ValueError("Revision receipt differs")
        revisions[name] = r
        if not r["audit"]["reasons"]:
            parent = name.removesuffix("-" + form)
            ranking.append(
                (
                    receipts[parent]["audit"]["nmse"],
                    len(r["spec"]["revision"]["free"]),
                    r["audit"]["targets"][finding["target"]]["error_sd"],
                    name,
                )
            )
    return revisions, {
        "plan": plan["artifact_sha256"],
        "parents": first["fits"],
        "forecast_leader": first["leaders"]["system"],
        "findings": findings,
        "edits": {k: r["artifact_sha256"] for k, r in revisions.items()},
        "qualified": [t[-1] for t in sorted(ranking)],
        "selection": min(ranking)[-1] if ranking else None,
    }


def run(packet: Path, root: Path, workers: int = 1) -> dict:
    """Resume parents and individual edits, re-derive every training decision."""
    if not 1 <= workers <= 12:
        raise ValueError("Expected 1 to 12 workers")
    with _lock(root):
        settings, train = _settings(packet)
        path = root / "plan.json"
        if path.exists():
            plan = sealed_read(path)
            if plan["settings"] != settings:
                raise ValueError("Training inputs or policy changed")
        else:
            plan = sealed_write(path, _plan(settings, train))
        data = {"system": train}
        # The existing worker's receipt path is its third argument.
        jobs = [
            (key, p, job, *rest) for key, job, p, *rest in base._jobs(root, plan, data)
        ]
        _complete(root, jobs, _fit, workers)
        receipts, first = base._results(root, plan, data)
        findings = {}
        jobs = list(_revision_jobs(root, plan, receipts, train, findings))
        _complete(root, jobs, _revision, workers)
        _, frozen = _decision(plan, receipts, first, jobs, findings)
        return sealed_write(root / "frozen.json", frozen)


def _fit(args):
    key, path, job, *rest = args
    return base._fit((key, job, path, *rest))


def verified(packet: Path, root: Path) -> tuple:
    """Refuse independent evaluation until every training choice is frozen."""
    frozen = sealed_read(root / "frozen.json")
    plan = sealed_read(root / "plan.json")
    settings, train = _settings(packet)
    if plan["settings"] != settings:
        raise ValueError("Training inputs or policy changed")
    receipts, first = base._results(root, plan, {"system": train})
    findings = {}
    jobs = list(_revision_jobs(root, plan, receipts, train, findings))
    revisions, expected = _decision(plan, receipts, first, jobs, findings)
    if frozen != expected | {"artifact_sha256": content_hash(expected)}:
        raise ValueError("Training decision differs")
    return plan, receipts, revisions, frozen, train


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--packet", type=Path, default=PACKET)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=1)
    opts = p.parse_args()
    record = run(opts.packet, opts.root, opts.workers)
    print("Decision", record["selection"] or "abstain", record["artifact_sha256"])
