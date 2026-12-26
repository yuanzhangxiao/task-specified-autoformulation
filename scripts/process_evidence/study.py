"""Checkpointed full-training revision from the authenticated combined ledger."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import controlled_recovery
from scripts.controlled_recovery import design, signals
from scripts.feedback_paths import integrate
from scripts.feedback_paths.public import Brief
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.joint_construction import deploy, panel, training
from scripts.joint_fitting import ledger, run

from . import (
    balance,
    campaign,
    clauses,
    coordinates,
    interpret,
    loss,
    optimize,
    order,
    proposals,
    stocks,
)

PUBLIC = "64701772a2d969ba63afc203fc92fc6351d6062e5793047a98cf442289125601"
SELECTED = "3c20ca1381a5a3423817e319ae46da3d8c7dc5e0d26d3d30f6b291b1da39ec90"
RECOVERY = "a5a3910bf8ebe860118eb2488f802ffb7fcb268cc247a6460a99bb3588927654"
METHOD = ids.PROJECT / "docs/PHASE_C_PROCESS_EVIDENCE_METHOD.md"


@dataclass(frozen=True)
class Case:
    key: str
    brief: Brief
    data: integrate.Data
    rows: list[dict]
    old: dict
    records: dict
    bound: dict
    binding: str


def fingerprint(modules):
    return {m.__name__: ids.sha(Path(m.__file__)) for m in modules}


def protocol(readings: str) -> dict:
    return {
        "public": PUBLIC,
        "replies": readings,
        "selection": SELECTED,
        "prior_joint": panel.JOINT,
        "recovery": RECOVERY,
        "prior_fitter": run.method(),
        "plan": ids.sha(campaign.PLAN),
        "method": ids.sha(METHOD),
        "budget": loss.LIMIT,
        "cap": proposals.CAP,
        "script": ids.sha(Path(__file__)),
        "sources": fingerprint(
            (
                balance,
                campaign,
                clauses,
                coordinates,
                interpret,
                loss,
                optimize,
                order,
                proposals,
                stocks,
                controlled_recovery,
                design,
                signals,
                deploy,
                panel,
                training,
                ids,
                locks,
            )
        ),
    }


def enroll(base: Path, folder: Path, pin: str):
    """Public texts, training rows and full-fit receipts only."""
    src = training.Sources.at(base, base / "joint-construction-20261226")
    decisions = deploy.decisions(src, SELECTED)
    original = src.original
    briefs = original.load()[1]
    if campaign.collect(folder, briefs, PUBLIC) != pin:
        raise ValueError("Different responses")
    reads = ids.read(folder / "processes.json", pin)["readings"]
    recovery = base / "orion-joint-fitting-20261226/recovery"
    old = ids.read(recovery / "manifest.json", RECOVERY)
    tasks = ledger.load(original, src.root / "fits", panel.JOINT)
    studies = {}
    for task in tasks:
        k = task.key
        b, prior = decisions[k]
        records, _ = panel.endpoints(task, recovery, old["tasks"][k], old["plan"])
        train = original.training(k, b, prior["parent"])[2]
        rows = train["rows"]
        if (
            len(rows) != ledger.EVENTS
            or prior["settings"] != task.data.info
            or ids.content_hash([b.task.model_dump(mode="json"), task.data.info, rows])
            != task.binding
        ):
            raise ValueError("Incomplete fitting data")
        bound = interpret.bind(b, prior["reading"], reads[k.split("/")[0]])
        studies[k] = Case(k, b, task.data, rows, prior, records, bound, task.binding)
    if studies.keys() != decisions.keys():
        raise ValueError("Incomplete study")
    return studies


def prepare(case: Case, pin: str):
    options, trace = proposals.nominate_all(
        case.brief, case.data, case.rows, case.records, case.bound
    )
    pairs = loss.projections(case.brief, case.rows, case.bound["process"])
    return locks.plain(
        {
            "key": case.key,
            "protocol": pin,
            "binding": case.binding,
            "parent": case.old[ids.DIGEST],
            "reading": case.bound,
            "contrasts": pairs,
            "options": options,
            "trace": trace,
        }
    )


def charge(option, record, plan):
    d = record["diagnostic"]
    if (
        record["option"] != option
        or record["plan"] != plan
        or d["budget"] != loss.LIMIT
        or not 1 <= d["calls"] <= loss.LIMIT
        or d["calls"] != sum(v["calls"] for v in d["work"].values())
        or len(d["trials"]) > 2
    ):
        raise ValueError("Different slot, work or input")


def execute(args):
    folder, brief, data, plan, label, option, pairs, verify = args
    path = folder / f"{label}.json"
    if path.is_symlink():
        raise ValueError("Linked receipt")
    if path.exists() and not verify:
        result = sealed_read(path)
    else:
        values = optimize.attempt(brief, data, option, pairs if option["focus"] else [])
        result = ids.write(path, locks.plain({"plan": plan, **values}))
    charge(option, result, plan)
    return label, result[ids.DIGEST]


def fit_cases(root: Path, studies: dict, pin: str, workers: int, verify: bool = False):
    if type(workers) is not int or workers < 1:
        raise ValueError("Positive worker count required")
    folder = root / "training"
    with _lock(folder), ProcessPoolExecutor(workers) as pool:
        plan = ids.write(folder / "protocol.json", protocol(pin))[ids.DIGEST]
        jobs = []
        result = {}
        for k, case in sorted(studies.items()):
            dst = folder / k
            item = ids.write(dst / "plan.json", prepare(case, plan))
            key = item[ids.DIGEST]
            result[k] = {"input": key, "receipts": {}}
            print(
                "Plan", k, len(item["options"]), item["reading"]["triggers"], flush=True
            )
            for label, opt in item["options"].items():
                args = (
                    dst,
                    case.brief,
                    case.data,
                    key,
                    label,
                    opt,
                    item["contrasts"],
                    verify,
                )
                jobs.append((k, args))
        for i, ((k, _), (label, digest)) in enumerate(
            zip(jobs, pool.map(execute, (args for _, args in jobs)), strict=True), 1
        ):
            result[k]["receipts"][label] = digest
            if not i % 10 or i == len(jobs):
                print(f"Completed {i}/{len(jobs)}", flush=True)
        if plan != ids.content_hash(protocol(pin)):
            raise ValueError("Fit dependencies changed during run")
        return ids.write(folder / "manifest.json", {"protocol": plan, "tasks": result})[
            ids.DIGEST
        ]


def load_fits(root: Path, studies: dict, pin: str, response: str):
    """Verify the entire chain before any new comparison."""
    folder = root / "training"
    book = ids.read(folder / "manifest.json", pin)
    if (
        book["protocol"] != ids.content_hash(protocol(response))
        or book["tasks"].keys() != studies.keys()
    ):
        raise ValueError("Wrong experiment or cases")
    out = {}
    for k, ref in book["tasks"].items():
        case = studies[k]
        job = ids.read(folder / k / "plan.json", ref["input"])
        if (
            job["binding"] != case.binding
            or job["key"] != k
            or job["reading"] != case.bound
            or job["parent"] != case.old[ids.DIGEST]
            or job["protocol"] != book["protocol"]
            or ref["receipts"].keys() != job["options"].keys()
        ):
            raise ValueError("Changed training assignments")
        records = {}
        for label, ticket in ref["receipts"].items():
            if Path(label).name != label:
                raise ValueError("Invalid receipt path")
            r = ids.read(folder / k / f"{label}.json", ticket)
            charge(job["options"][label], r, ref["input"])
            records[label] = r
        out[k] = job, records
    return out


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("public_replies")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cases = enroll(a.base, a.folder, a.public_replies)
    print(fit_cases(a.folder, cases, a.public_replies, a.workers, a.verify))


if __name__ == "__main__":
    cli()
