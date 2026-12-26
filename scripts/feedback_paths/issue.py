"""Seal all forecasts before scoring. Only schedules reach the ODE predictor."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.efficient_assessment.pilot_check import check_curve
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.route_replay import api

from . import fit, graph, integrate, trials
from .nominate import POLICIES
from .public import PILOT, Brief

PARENT_ISSUE = "514821f42bdda118aa38ebf14cae9dae7fe4757a93056deadb4dbfdd83e40682"
HISTORICAL = "6e5e71f5197868b15a0fab15263231e9f6cd5ae8b20644b49a9e2f18fc6a5dd4"
METHODS = ("original", *POLICIES)


def schedule_only(brief: Brief, requests: list[dict]):
    """Reject any additional data even on a numerical-only export."""
    names = integrate.layout(brief)
    for item in requests:
        ids.exact(item, {"time", "inputs", "initial", "auxiliaries", "covariates"})
        for key in ("inputs", "initial", "auxiliaries", "covariates"):
            ids.exact(item[key], set(names["targets" if key == "initial" else key]))
        n = len(item["time"])
        for g in ("inputs", "auxiliaries"):
            if any(len(v) != n for v in item[g].values()):
                raise ValueError("Incomplete forcing")
        if n < 2 or np.any(np.diff(item["time"]) <= 0):
            raise ValueError("Need increasing schedule times")


def simulate(brief: Brief, settings: dict, record: dict, request: dict):
    """One curve, all simultaneous dynamic coordinates, no event index."""
    schedule_only(brief, [request])
    if record["result"]["issues"]:
        raise ValueError("Ineligible trial")
    model = graph.restore(brief, record["option"]["model"])
    field = integrate.Field.build(brief, model)
    mesh = integrate.Mesh.build(brief, settings, [request])
    p = np.array(record["result"]["theta"])
    if (
        any(not f.free and p[i] < 0 for i, f in enumerate(model.flows))
        or any(p[j] <= 0 for j in field.widths.values())
        or any(
            model.hidden[i - len(brief.y)] == "stock" and p[j] < 0
            for i, j in field.initials.items()
        )
    ):
        raise ValueError("Invalid fitted signs")
    x, status = fit.check(field, mesh, p)
    if status["issues"]:
        return None, status
    (curve,) = mesh.outputs(x, [request], brief.task.names("targets"))
    checks = check_curve(
        request["initial"], len(request["time"]), brief.task.domains, curve
    )
    if checks["issues"]:
        return None, checks
    return curve, status


def legacy(item: dict, origin: str, issues: list[str] | None = None) -> dict:
    """A computed trajectory does not establish a scientific mechanism."""
    return {
        "origin": origin,
        "method": item["method"],
        "model": item["model"],
        "fallback": bool(issues or item["fallback"]),
        "scientific_eligible": item["scientific_eligible"],
        "predicted": item["predicted"],
        "issues": issues or [],
    }


def forecasts(
    brief: Brief,
    info: dict,
    records: dict,
    requests: list[dict],
    original: list[dict],
    parents: list[dict],
) -> list[dict]:
    schedule_only(brief, requests)
    results = []
    for q, ref, parent in zip(requests, original, parents, strict=True):
        digest = ids.content_hash(q)
        if parent["design"] != digest or ref["design"] != digest:
            raise ValueError("Wrong forecast order")
        values = {"original": legacy(ref, "historical")}
        done = {}
        for arm in POLICIES:
            choice = info["selected"][arm]["key"]
            if choice not in done:
                if choice in ("parent", "numerical_only"):
                    rec = legacy(parent, choice)
                    if choice == "numerical_only":
                        rec["scientific_eligible"] = False
                else:
                    trial = records[choice]
                    curve, check = simulate(brief, info["settings"], trial, q)
                    if curve is None:
                        rec = legacy(parent, "return_to_parent", check["issues"])
                    else:
                        rec = {
                            "origin": trial["option"]["origin"],
                            "method": trial["option"]["label"],
                            "model": trial[ids.DIGEST],
                            "fallback": False,
                            "scientific_eligible": True,
                            "predicted": curve,
                            "issues": [],
                            "audit": check,
                        }
                done[choice] = rec
            values[arm] = done[choice] | {"selected": choice}
        for v in values.values():
            if check_curve(
                q["initial"], len(q["time"]), brief.task.domains, v["predicted"]
            )["issues"]:
                raise ValueError("Unrecorded sign or initialization failure")
        results.append({"design": digest, "arms": values})
    return results


def frozen(study: trials.Study, pin: str):
    _, _, parents = study.load()
    ledger = ids.read(study.folder / "all.json", pin)
    expected = ids.content_hash(trials.protocol())
    if (
        set(ledger["tasks"]) != set(parents)
        or ledger["plan"] != expected
        or not ledger["offers"]
    ):
        raise ValueError("Different training method or incomplete comparison")
    return ledger


def read_trials(folder: Path, pin: str):
    info = ids.read(folder / "all.json", pin)
    receipts = {
        k: ids.read(folder / (k + ".json"), s) for k, s in info["trials"].items()
    }
    choices = {}
    for k, r in receipts.items():
        trials.charge(r["result"])
        flows = r["option"]["model"]["flows"]
        cost = (
            len(r["option"]["model"]["hidden"]),
            len(flows),
            sum(
                int(f["shape"] != "level") + max(0, len(f["factors"]) - 1)
                for f in flows
            ),
        )
        choices[k] = r["result"] | {"cost": cost}
    if (
        set(info["rosters"]) != set(POLICIES)
        or any(name not in receipts for arm in info["rosters"].values() for name in arm)
        or trials.decision(choices, info["rosters"], info["parent_loss"])
        != info["selected"]
    ):
        raise ValueError("Fitting decision cannot be reproduced")
    return info, receipts


def source(study: trials.Study, folder: str, pin: str, k: str, entry: dict):
    path = study.replay / folder
    record = ids.read(path / "manifest.json", pin)["tasks"][k]
    book = ids.read(path / k / "forecasts.json", record["forecast"])
    if (
        book["request"] != entry["request"]
        or book["indices"] != entry["request_indices"]
    ):
        raise ValueError("Different schedule binding")
    return book


def issue_one(item):
    study, key, brief, entry, decision, plan, verify = item
    dest = study.folder / "issued" / key
    with trials._lock(dest):
        path = dest / "forecasts.json"
        if path.exists() and not verify:
            v = trials.sealed_read(path)
            if v["plan"] != plan or v["decision"] != decision:
                raise ValueError("Issuance is bound to another plan")
            return key, v[ids.DIGEST]
        info, receipts = read_trials(study.folder / "fits" / key, decision)
        current = source(study, "issued", HISTORICAL, key, entry)
        initial = source(study, "parent-issued", PARENT_ISSUE, key, entry)
        if initial["package"] != info["parent"] or info["key"] != key:
            raise ValueError("Changed common parent")
        req = ids.read(study.pilot / "requests" / (key + ".json"), entry["request"])[
            "schedules"
        ]
        ref = initial["predictions"]
        if verify:
            direct = api.predict_public(
                study.replay / "parents" / key, info["parent"], list(reversed(req))
            )
            if direct != list(reversed(ref)):
                raise ValueError("Detached parent replay mismatch")
        order = slice(None, None, -1 if verify else 1)
        issued = forecasts(
            brief, info, receipts, req[order], current["predictions"][order], ref[order]
        )[order]
        result = ids.write(
            path,
            locks.plain(
                {
                    "plan": plan,
                    "decision": decision,
                    "indices": entry["request_indices"],
                    "key": key,
                    "forecasts": issued,
                }
            ),
        )
        print("Issued", key, len(issued), flush=True)
        return key, result[ids.DIGEST]


def issue(study: trials.Study, pin: str, workers=1, verify=False):
    if workers not in (1, 2, 3):
        raise ValueError("Use one to three workers")
    index, briefs, _ = study.load()
    ledger = frozen(study, pin)
    root = study.folder / "issued"
    plan = ids.write(
        root / "plan.json",
        {
            "source": ids.sha(Path(__file__)),
            "training": pin,
            "stage": PILOT,
            "historical": HISTORICAL,
            "parent": PARENT_ISSUE,
        },
    )[ids.DIGEST]
    items = [
        (study, k, briefs[k.split("/")[0]], v, ledger["tasks"][k], plan, verify)
        for k, v in sorted(index["tasks"].items())
    ]
    with ProcessPoolExecutor(workers) as pool:
        records = dict(pool.map(issue_one, items))
    return ids.write(root / "manifest.json", {"plan": plan, "tasks": records})[
        ids.DIGEST
    ]


if __name__ == "__main__":
    parser = trials.cli()
    parser.add_argument("pin")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    print(issue(trials.Study(a.pilot, a.replay, a.folder), a.pin, a.workers, a.verify))
