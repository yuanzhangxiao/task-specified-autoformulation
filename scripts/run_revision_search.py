"""Fit paired input revisions on training rows and seal the search checkpoints."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import common_input_revision as common
from autoformalism.research import discovery_checks as checks
from autoformalism.research import input_contrast_revision as edits
from autoformalism.research import revision_search as rs
from autoformalism.research.fitting_input_support import analyze_support
from autoformalism.staged_topology import content_hash
from scripts import run_staged_fitting as pilot
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/orion-revision-fitting-20261212")
COLD = Path("output/input-revision-folds-20261212")
SOURCE = Path("output/common-input-transfer-20261212-v2")
WARM_SHA = "2267db9e96b54c21655b65ec735f59959dedc1c0e92496aff1fb642d412e5a0b"
COLD_SHA = "b066f61172eb05297947101d79280cd92d807e5e96c85fd02f9130fac8588373"
SETTINGS = {"seed": 100, "calls": 500}


def identity() -> dict:
    return pilot._identity() | {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), *(Path(m.__file__) for m in (common, edits, rs)))
    }


def _match(item: dict, warm: dict, panel: dict, contract: dict) -> None:
    """A calibration may change parameter values only, on its own fitting rows."""
    child = item["spec"]
    values = warm["spec"]["formula"]["parameters"]
    restored = child | {"formula": child["formula"] | {"parameters": values}}
    if (
        warm["task"] != panel["task"]
        or warm["contract"] != contract
        or warm["fit_ids"] != panel["fit_ids"]
        or warm["fit_data_sha256"] != panel["fit_data_sha256"]
        or warm["parent_id"] != item["parent_id"]
        or warm["pairs"] != item["pairs"]
        or child["formula"]["parameters"].keys() != values.keys()
        or restored != warm["spec"]
    ):
        raise ValueError("Calibration is not a matched sibling")


def intake() -> tuple:
    """Bind every request to the panel and verify warm and cold provenance."""
    setup, panels, tasks = pilot.inputs(COLD)
    warm = sealed_read(SOURCE / "warm-starts.json")
    frozen = sealed_read(SOURCE / "frozen.json")
    if (
        setup["panels"] != COLD_SHA
        or warm["artifact_sha256"] != WARM_SHA
        or warm["frozen"] != frozen["artifact_sha256"]
    ):
        raise ValueError("Unexpected intake version")
    calibrated = {
        (r["panel"], r["parent_id"], r["spec"]["revision"]["form"]): r
        for r in warm["models"].values()
    }
    requests, matched = {}, set()
    for panel, packet in panels.items():
        task = packet["task"]
        for item in packet["candidates"]:
            parent = item["parent_id"]
            pairs = packet["nominations"][parent]["pairs"]
            data = item | {"panel": panel, "task": task, "pairs": pairs}
            requests["cold-" + item["id"]] = data | {"start": "cold"}
            key = (panel, parent, item["form"])
            if key in calibrated:
                record = calibrated[key]
                _match(data, record, packet, setup["contracts"][task])
                if frozen["cases"][parent] != record["source"] or key in matched:
                    raise ValueError("Unexpected calibration receipt")
                matched.add(key)
                requests["warm-" + item["id"]] = data | {
                    "start": "warm",
                    "spec": record["spec"],
                }
    if len(matched) != len(warm["models"]) or len(requests) != 85:
        raise ValueError("Incomplete request intake")
    plan = {
        "protocol": "joint-input-revision-1",
        "warm": WARM_SHA,
        "cold": COLD_SHA,
        "source": frozen["artifact_sha256"],
        "training": setup["training"],
        "omitted": setup["omitted"],
        "contracts": setup["contracts"],
        "settings": SETTINGS,
        "code": identity(),
        "runtime": setup["runtime"],
        "requests": {k: content_hash(v) for k, v in requests.items()},
    }
    jobs = {}
    for key, item in sorted(
        requests.items(), key=lambda kv: (kv[1]["start"] == "cold", kv[0])
    ):
        task = item["task"]
        ids = panels[item["panel"]]["fit_ids"]
        train = [r for r in tasks[task] if r["trajectory_id"] in ids]
        jobs[key] = (setup["contracts"][task], item, train)
    return plan, jobs, tasks


def prepare(contract: dict, item: dict, train: list[dict], seed: int):
    spec = item["spec"]
    support = analyze_support(contract, spec, train)
    if (
        support != item["support"]
        or support["missing"]
        or support["missing_inputs"]
        or checks.preflight(contract, spec, train)["reasons"]
    ):
        raise ValueError("Changed admission for input revision")
    return rs.ResponseObjective(rs.Search(contract, spec, train, support, seed), item)


def _compute(inputs: tuple, settings: dict) -> dict:
    obj = prepare(*inputs, settings["seed"])
    e = obj.engine
    return {
        "fit_ids": [r.trajectory_id for r in e.rows],
        "fit_data_sha256": content_hash(e.train),
        "starts": [x.tolist() for x in e.starts],
        "coordinates": e.keys,
        "profile": {e.names[j]: [e.keys[k], a] for j, k, a, _ in obj.adjust},
        "policies": {p: rs.search(obj, p, settings["calls"]) for p in rs.POLICIES},
    }


def _job(args: tuple) -> tuple:
    root, digest, name, inputs, settings = args
    checkpoint(
        root, name, content_hash([digest, name]), partial(_compute, inputs, settings)
    )
    return name, sealed_read(root / f"{name}.json")["artifact_sha256"]


def run(root: Path, workers: int = 1) -> dict:
    """The optimizer never receives omitted observations or old parent vectors."""
    if not 1 <= workers <= 12:
        raise ValueError("Expected 1 to 12 workers")
    with _lock(root):
        plan, jobs, _ = intake()
        receipt = sealed_write(root / "search-plan.json", plan)
        digest = receipt["artifact_sha256"]
        dest = root / "search"
        if (root / "search.json").exists() and any(
            not (dest / f"{name}.json").exists() for name in jobs
        ):
            raise ValueError("Missing sealed search")
        queue = [(dest, digest, k, v, plan["settings"]) for k, v in jobs.items()]
        print(f"Verified {len(queue)} fitting requests", flush=True)
        with ProcessPoolExecutor(workers) as pool:
            records = {}
            for i, (name, sha) in enumerate(pool.map(_job, queue), 1):
                records[name] = sha
                if i % 5 == 0 or i == 7:
                    print(f"Search checkpoints {i}/{len(queue)}", flush=True)
        if plan["code"] != identity():
            raise ValueError("Numerical source changed during search")
        return sealed_write(root / "search.json", {"plan": digest, "fits": records})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
