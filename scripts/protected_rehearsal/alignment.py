"""Secondary solver control on the exact opportunities already offered to each case."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts import orion_aligned_response
from scripts.coupled_revision import numeric, protocol, records, trial
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold

from . import audit, policy, predict, response, run, search

PLAN = Path("docs/PHASE_C_RESPONSE_ALIGNMENT_CONTROL.md")


def _anchors(folder: Path, baseline: dict):
    """Include intermediate commitments, not only the final coefficient fit."""
    pool = {"parent": baseline["stages"]["parent"]}
    for name in baseline["anchors"]:
        if name in pool:
            continue
        tag = name.rsplit("-audit", 1)[0]
        if tag not in baseline["receipts"] or Path(tag).name != tag:
            raise ValueError("Unknown commitment")
        receipt = sealed_read(folder / (tag + ".json"))
        if receipt["artifact_sha256"] != baseline["receipts"][tag]:
            raise ValueError("Different commitment")
        (point,) = (q for q in receipt["value"]["admitted"] if q["id"] == name)
        pool[name] = point
    refs = [pool[k] for k in baseline["anchors"]]
    if not refs or refs[-1] != baseline["stages"]["simple"]:
        raise ValueError("Unexpected response origin")
    return refs


def _fit(job, refs, focus, ranked, prior):
    """Check calibration independently on both grids and retain all attempts."""
    tag = prior["tag"]
    system = response.Transform(
        job.study, job.grid, refs[-1], ranked, prior.get("offer"), tag != "focused0"
    )
    if (
        list(system.coords) != prior["coords"]
        or system.logs.tolist() != prior["log_span"]
        or system.steps.tolist() != prior["steps"]
    ):
        raise ValueError("Solver control changed coordinates")
    local = system.study
    fit = orion_aligned_response.solve(
        local.rows,
        local.team.law.targets,
        system,
        focus=focus,
        references=[v["review"]["report"] for v in refs],
        limit=trial.LIMIT,
    )
    engine = system.engine
    if (
        engine.calls != fit["calls"]
        or engine.calls > trial.LIMIT
        or len(fit["checkpoints"]) > 3
    ):
        raise ValueError("Solver control exceeded the declared budget")
    log = {
        "tag": tag,
        "calls": engine.calls,
        "status": fit["diagnostics"]["stop"],
        "derivative_replays": engine.forward.calls if engine.forward else 0,
        "audits": [],
        "integrations": 0,
    }
    winners = []
    for i, z in enumerate(fit["checkpoints"]):
        choice = f"{tag}-aligned{i}"
        m = system.model(z)
        check = local.review(m, job.grid)
        log["integrations"] += check["integrations"]
        point = None
        if "report" in check:
            point = policy.match(check["report"], focus)
            sample = numeric.replay(local.team, m, job.grid["check"])
            log["integrations"] += 1
            second = policy.match(local.report(m, sample), focus)
            check.update(coarse_pair=second, coarse_adequate=second["adequate"])
        lost = policy.guard(check, refs, focus=focus)
        log["audits"].append(
            {
                "id": choice,
                "z": z,
                "violations": lost,
                "contrast": point,
                "nmse": check.get("report", {}).get("nmse"),
            }
        )
        if not lost:
            winners.append(
                {"id": choice, "model": m, "review": check, "route": system.route}
            )
    return {"slot": log, "choices": winners, "diagnostics": fit["diagnostics"]}


def compare(study, proof, record, refs, job):
    focus = record["recovery"]["focus"]
    if focus != policy.missing(
        refs[-1]["review"]["report"], study.rows, study.team.law.targets
    ):
        raise ValueError("Different nomination")
    original = [r for r in record["slots"] if r["tag"].startswith(("focused", "route"))]
    ranked = record["recovery"]["refit"]["ranked"]
    logs = []
    chosen = None
    routes = []
    for row in original:
        tag = row["tag"]
        fixed = {k: row.get(k) for k in ("coords", "log_span", "steps", "offer")}
        receipt = job.save(
            tag,
            [fixed, focus, ranked, record["anchors"]],
            lambda r=row: _fit(job, refs, focus, ranked, r),
        )
        logs.append(receipt["slot"])
        if receipt["choices"]:
            if tag.startswith("focused"):
                if chosen is None:
                    chosen = policy.simplest(receipt["choices"])
            else:
                routes.extend(receipt["choices"])
    if chosen is not None:
        result = "refit_repaired"
    elif routes:
        chosen = policy.simplest(routes)
        result = "graph_repaired"
    else:
        chosen = refs[-1]
        result = "kept"
    decision = record | {"stages": record["stages"] | {"final": chosen}}
    rule = predict.rule(decision, "final")
    replay = audit._check(
        study, proof, [inputs(r) for r in study.rows], chosen, rule, job.grid
    )
    if result != "kept":
        team, _ = predict.bind(
            study.record, rule, proof, [inputs(r) for r in study.rows]
        )
        checked = replace(study, team=team)
        m = chosen["model"]
        second = numeric.replay(team, m, job.grid["check"])
        matches = policy.match(checked.report(m, second), focus)
        if not matches["adequate"] or policy.guard(chosen["review"], refs, focus=focus):
            raise ValueError("The control did not pass independent admission")
    return {
        "original": run.budget(original),
        "effort": run.budget(logs),
        "outcome": result,
        "report": chosen["review"]["report"],
        "rule": rule,
        "cost": list(policy.cost(chosen)),
        "metrics": replay["metrics"],
        "equations": replay["equations"],
        "slots": logs,
    }


def _one(root, public, name, ref, ledger, pin):
    original = run.load(root, ref, ledger, name)
    folder, key = protocol.assignment(root / "alignment", pin, ref)
    with _lock(folder):
        if (folder / "decision.json").is_file():
            run.check_folder(folder, key)
        if original["recovery"]["focus"]:
            prior, _ = protocol.assignment(root / "revision", ledger["plan"], ref)
            refs = _anchors(prior, original)
            _, _, proof, study = run.case(root, public, name, ref)
            job = search.Search(study, folder, key, original["grid"])
            response_check = compare(study, proof, original, refs, job)
        else:
            response_check = {"outcome": original["recovery"]["outcome"]}
        saved = sealed_write(
            folder / "decision.json",
            locks.plain(
                {
                    "key": key,
                    "source": original["artifact_sha256"],
                    "receipts": run.receipts(folder),
                    "alternative": response_check,
                }
            ),
        )
    print("aligned", name, response_check["outcome"], flush=True)
    return saved["artifact_sha256"]


def identity():
    return {
        "implementation": run.identity("alignment"),
        "checks": audit.identity(),
        "design": content_hash(PLAN.read_text()),
        "optimizer": content_hash(Path(orion_aligned_response.__file__).read_text()),
    }


def experiment(root, public, workers):
    if workers < 1:
        raise ValueError("Need a positive worker count")
    refs, ledger = run.roster(root)
    directory = root / "alignment"
    cold.separate(directory, [public])
    with _lock(directory):
        code = identity()
        pin = locks.pin(directory, {"primary": ledger["artifact_sha256"]}, code)
        jobs = {k: (root, public, k, v, ledger, pin) for k, v in refs.items()}
        outputs = execute(_one, jobs, workers)
        if identity() != code or (refs, ledger) != run.roster(root):
            raise ValueError("Different solver control")
        return sealed_write(
            directory / "manifest.json", {"plan": pin, "tasks": outputs}
        )


def read(root, refs, ledger):
    directory = root / "alignment"
    pin = cold.check_plan(directory, {"primary": ledger["artifact_sha256"]}, identity())
    items = sealed_read(directory / "manifest.json")
    if items["plan"] != pin or items["tasks"].keys() != refs.keys():
        raise ValueError("Solver experiment not verified")
    out = {}
    for name, ref in refs.items():
        folder, key = protocol.assignment(directory, pin, ref)
        q = run.check_folder(folder, key, items["tasks"][name])
        records.same(
            q["source"], ledger["tasks"][name], "Results refer to different primary"
        )
        out[name] = q["alternative"]
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--public", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(experiment(args.root, args.public, args.workers)["artifact_sha256"])
