"""Audit sealed revision searches, freeze training choices, then forecast omissions."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import discovery_checks as checks
from autoformalism.research import input_revision_metrics as metrics
from autoformalism.research import revision_qualification as qualification
from autoformalism.staged_topology import content_hash
from scripts import run_revision_search as search
from scripts.run_public_cstr_discovery import checkpoint


def _identity() -> dict:
    return search.identity() | {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path(metrics.__file__), Path(qualification.__file__))
    }


def _parent(item: dict, train: list[dict], cases: dict) -> dict | None:
    """Use a previously admitted parent only as a reference for the same fold."""
    key = item["parent_id"]
    receipt = sealed_read(search.SOURCE / "cases" / f"{key}.json")
    case = receipt["result"]
    if (
        receipt["artifact_sha256"] != cases[key]
        or case["parent_id"] != key
        or case["kind"] != "natural"
        or case["panel"] != item["panel"]
        or case["task"] != item["task"]
        or case["fit_ids"] != [r["trajectory_id"] for r in train]
    ):
        raise ValueError("Different parent calibration")
    if item["start"] == "warm" and case["selected"] != item["form"]:
        raise ValueError("Expected accepted calibrated edit")
    return case.get("parent")


def _fit(inputs, saved, parent):
    contract, item, train = inputs
    reference = parent["formula"]["parameters"] if parent else None
    obj = search.prepare(contract, item, train, search.SETTINGS["seed"])
    return qualification.qualify(obj, item, saved, reference)


def _job(args: tuple) -> tuple:
    root, plan, key, inputs, parent, sha = args
    saved = sealed_read(root / "search" / f"{key}.json")
    if saved["artifact_sha256"] != sha or saved["upstream"] != content_hash(
        [plan["search_plan"], key]
    ):
        raise ValueError("Different numerical search receipt")
    checkpoint(
        root / "fits",
        key,
        content_hash([plan["artifact_sha256"], key]),
        partial(_fit, inputs, saved["result"], parent),
    )
    return key, sealed_read(root / "fits" / f"{key}.json")["artifact_sha256"]


def _forecast(inputs: tuple, result: dict, held: list[dict], parent) -> dict:
    """Each fixed endpoint gets the same omitted events. Never update parameters."""
    contract, item, train = inputs
    if result["fit_ids"] != [r["trajectory_id"] for r in train] or set(
        result["fit_ids"]
    ) & {r["trajectory_id"] for r in held}:
        raise ValueError("Forecast and fitting rows overlap or changed")
    scores = {}
    models = {k: (item["spec"], v["fit"]) for k, v in result["arms"].items()}
    if parent:
        scales = {
            k: max(
                float(np.std(np.concatenate([r["targets"][k] for r in train]))), 1e-8
            )
            for k in contract["targets"]
        }
        models["parent"] = (
            parent,
            {"parameters": parent["formula"]["parameters"], "scales": scales},
        )
    for k, (spec, fit) in models.items():
        if fit is None:
            scores[k] = {
                "nmse": None,
                "per_target": {},
                "reasons": ["no fitting endpoint"],
            }
            continue
        replay = checks.replay(spec, fit, held, "train", contract)
        events = {}
        for c in replay["curves"]:
            loss, targets = checks.error([c], fit["scales"])
            events[c["trajectory_id"]] = {"nmse": loss, "per_target": targets}
        scores[k] = replay | {"events": events}
    return scores


def _assess(root, plan, jobs, tasks, parents, frozen):
    results = {}
    for key, inputs in jobs.items():
        _, item, _ = inputs
        saved = sealed_read(root / "fits" / f"{key}.json")
        if saved["artifact_sha256"] != frozen["fits"][key] or saved[
            "upstream"
        ] != content_hash([plan["artifact_sha256"], key]):
            raise ValueError("Changed qualification")
        result = saved["result"]
        ids = plan["omitted"][item["panel"]]
        held = [r for r in tasks[item["task"]] if r["trajectory_id"] in ids]
        if sorted(r["trajectory_id"] for r in held) != sorted(ids):
            raise ValueError("Different omitted set")
        scores = checkpoint(
            root / "assessment",
            key,
            content_hash([frozen["artifact_sha256"], key]),
            partial(_forecast, inputs, result, held, parents[key]),
        )
        results[key] = result | {
            "omitted": ids,
            "changed_input_events": [
                r["trajectory_id"]
                for r in held
                if any(
                    x != item["spec"]["revision"]["baseline"]
                    for x in r["inputs"][item["driver"]]
                )
            ],
            "arms": {
                k: {n: x for n, x in a.items() if n not in ("fit", "audit")}
                for k, a in result["arms"].items()
            },
            "scores": {
                k: {n: x for n, x in s.items() if n != "curves"}
                for k, s in scores.items()
            },
        }
    return sealed_write(
        root / "summary.json", {"frozen": frozen["artifact_sha256"], "results": results}
    )


def run(root: Path, workers: int = 1) -> dict:
    """Resume searches and fitting decisions separately from omitted-event scoring."""
    record = search.run(root, workers)
    with _lock(root):
        setup, jobs, tasks = search.intake()
        source = sealed_read(search.SOURCE / "frozen.json")
        if (
            record["plan"] != content_hash(setup)
            or record["fits"].keys() != jobs.keys()
            or source["artifact_sha256"] != setup["source"]
        ):
            raise ValueError("Search, case or intake changed")
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": "matched-revision-review-1",
                "search": record["artifact_sha256"],
                "search_plan": record["plan"],
                "code": _identity(),
                "omitted": setup["omitted"],
            },
        )
        if (root / "frozen.json").exists() and any(
            not (root / "fits" / f"{k}.json").exists() for k in jobs
        ):
            raise ValueError("Missing frozen qualification")
        parents = {
            k: _parent(item, train, source["cases"])
            for k, (_, item, train) in jobs.items()
        }
        queue = [
            (root, plan, k, v, parents[k], record["fits"][k]) for k, v in jobs.items()
        ]
        with ProcessPoolExecutor(workers) as pool:
            fits = {}
            for i, (name, digest) in enumerate(pool.map(_job, queue), 1):
                fits[name] = digest
                if i % 10 == 0 or i == 7:
                    print(f"Qualified or accounted for {i}/{len(jobs)}", flush=True)
        if _identity() != plan["code"]:
            raise ValueError("Numerical sources changed")
        frozen = sealed_write(
            root / "frozen.json", {"plan": plan["artifact_sha256"], "fits": fits}
        )
        print(
            "Frozen all fitting decisions. Forecasting omitted training events.",
            flush=True,
        )
        return _assess(root, plan, jobs, tasks, parents, frozen)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=search.ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
