"""Compare two disposal floors with frozen dynamics on the same fitting events."""

from __future__ import annotations

import hashlib
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import revision_feasibility as fitting
from autoformalism.research import revision_qualification as qualification
from autoformalism.research.revision_search import MARGIN_SD, ResponseObjective
from autoformalism.research.trajectory_function_fitting import _Rollout
from autoformalism.staged_topology import content_hash
from scripts import report_revision_feasibility as report
from scripts import retry_revision_rates as retry
from scripts import run_revision_search as search
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/orion-disposal-floor-20261213")
RETRY = "3d3e1bb77fcd76dd38c2ae1c971c8e77f7ab714a99f417aed01c7a37b12fdd1c"
SEARCH = "26f3f98beabb80876cdc10d93fcadbb2ff77133fde382e376e73014f1195ff21"
CASES = ("A-14", "A-16", "A-28", "A-29", "D-27", "D-28", "D-29")


def _intake() -> dict:
    """Authenticate both study stages and keep only the original twelve fit rows."""
    first = report._fits(retry.pilot.ROOT, retry.SOURCE)
    extra = report._fits(retry.ROOT, RETRY)
    manifest = sealed_read(search.ROOT / "search.json")
    plan = sealed_read(search.ROOT / "search-plan.json")
    current, jobs, _ = search.intake()
    if (
        manifest["artifact_sha256"] != SEARCH
        or manifest["plan"] != plan["artifact_sha256"]
        or plan != current | {"code": plan["code"], "artifact_sha256": manifest["plan"]}
    ):
        raise ValueError("Changed training panel")
    cases = {}
    for case in CASES:
        key = f"cold-t2-easy-{case}"
        original = sealed_read(search.ROOT / "search" / f"{key}.json")
        _, arm, _ = report.endpoint(first[key], extra.get(key))
        _, item, train = jobs[key]
        ids = [r["trajectory_id"] for r in train]
        if (
            original["artifact_sha256"] != manifest["fits"][key]
            or original["result"]["fit_data_sha256"] != content_hash(train)
            or original["result"]["fit_ids"] != ids
            or first[key]["fit_ids"] != ids
            or (key in extra and extra[key]["fit_ids"] != ids)
            or len(set(ids)) != 12
            or set(ids).intersection(plan["omitted"][item["panel"]])
            or item["spec"]["evidence"]["offsets"] != {"U": "Uii"}
        ):
            raise ValueError("Different disposal fitting rows")
        cases[key] = (jobs[key], arm)
    return cases


def _project(obj: ResponseObjective, params: dict) -> dict:
    """Reproduce the old projection and tighten only the meal removal rows."""
    e = obj.engine
    model = fitting.Projected(obj)
    j = model.readout.target
    channel = e.spec["evidence"]["offsets"][e.names[j]]
    extra = fitting.removals(obj)
    offset = np.concatenate([r.auxiliaries[channel] for r in extra])
    stricter = model.floor.copy()
    stricter[e.obs.shape[1] :] = np.maximum(offset, 0) + MARGIN_SD * e.scale[j]
    x = e.vector(params)
    for floor in (model.floor, stricter):
        y = x.copy()
        model.readout.project(e.model.run(model.records, x), y, model.weight, floor)
        if floor is model.floor and not np.allclose(y, x, atol=1e-10, rtol=1e-10):
            raise ValueError("Unreproduced original disposal fit")
    if not np.array_equal(x[model.active], y[model.active]):
        raise ValueError("Changed dynamics")
    return dict(zip(e.keys, y.tolist(), strict=True))


def _score(obj: ResponseObjective, item: dict, params: dict) -> dict:
    """Independently verify all original admission checks on the restored formula."""
    point = {"parameters": params, "calls": 0, "stop": "conditional_projection"}
    arm = qualification._arm(obj, item, "protected", [[point]], None)
    if not arm["passed"]:
        raise ValueError(f"Unqualified projection {arm['reasons']}")
    metrics = arm["metrics"]
    features = arm["audit"]["features"]
    removal = features["remove_meal_rate_g_per_min"]
    minimum = min(r["minimum_counterfactual_component"] for r in removal.values())
    return {
        "admitted": True,
        "parameters": params,
        "loss": arm["loss"],
        "nmse": metrics["nmse"],
        "per_target": metrics["per_target"],
        "by_event": metrics["by_event"],
        "minimum_U_minus_Uii": min(features[f"min_component_{i}"] for i in (2, 4)),
        "minimum_no_meal_U_minus_Uii": minimum,
        "component_passed": minimum >= -1e-10,
    }


def _compare(inputs: tuple, arm: dict) -> dict:
    """Hold every dynamic coefficient fixed and compare both original-grid replays."""
    obj = search.prepare(*inputs, search.SETTINGS["seed"])
    e = obj.engine
    params = arm["fit"]["parameters"]
    strict = _project(obj, params)
    old, new = [_score(obj, inputs[1], x) for x in (params, strict)]
    if not new["component_passed"]:
        raise ValueError("Negative removal component after original-grid replay")
    if not np.isclose(old["loss"], arm["loss"], atol=1e-12, rtol=1e-10):
        raise ValueError("Baseline loss changed")
    rows = e.rows + fitting.removals(obj)
    gaps = {"Gp": 0.0, "I": 0.0}
    for steps in (2, 4):
        model = _Rollout(e.graph, e.formula, e.names, steps)
        records = [model.record(r) for r in rows]
        a, b = [model.run(records, e.vector(x)) for x in (params, strict)]
        for (y, _), (z, _) in zip(a, b, strict=True):
            for name in gaps:
                j = e.names.index(name)
                gaps[name] = max(gaps[name], float(np.max(abs(y[j] - z[j]))))
    if max(gaps.values()) > 1e-10:
        raise ValueError("Disposal projection changed other targets")
    return {
        "ids": [r.trajectory_id for r in e.rows],
        "original": old,
        "strict": new,
        "max_abs_change": gaps,
        "relative_change": {
            "nmse": new["nmse"] / old["nmse"] - 1,
            "loss": new["loss"] / old["loss"] - 1,
            "U": new["per_target"]["U"] / old["per_target"]["U"] - 1,
        },
    }


def _identity() -> dict:
    return retry.identity() | {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path(report.__file__))
    }


def run(root: Path = ROOT) -> dict:
    """Save one immutable checkpoint per equation. No omitted forecasts."""
    identity = _identity()
    root = root / content_hash(identity)[:12]
    with _lock(root):
        cases = _intake()
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": "disposal-floor-1",
                "code": identity,
                "upstream": [SEARCH, retry.SOURCE, RETRY],
                "margin_sd": MARGIN_SD,
                "cases": sorted(cases),
            },
        )
        digest = plan["artifact_sha256"]
        results = {
            key: checkpoint(
                root / "cases",
                key,
                content_hash([digest, key]),
                partial(_compare, *case),
            )
            for key, case in cases.items()
        }
        if _identity() != plan["code"]:
            raise ValueError("Source changed during comparison")
        return sealed_write(root / "summary.json", {"plan": digest, "results": results})


if __name__ == "__main__":
    print(ROOT / content_hash(_identity())[:12] / "summary.json")
    print(run()["artifact_sha256"])
