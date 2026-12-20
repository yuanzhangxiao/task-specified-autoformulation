"""Post-hoc mesh sensitivity only. Never select, refit or replace a forecast."""

from __future__ import annotations

from copy import deepcopy
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_family import optimize, predict, resolution, search
from scripts.graph_release import locks, release
from scripts.orion_grouped import cold
from scripts.orion_grouped import panel as ledger

from . import joint, panel


def audit(rows, parent, trial, req, failed):
    """Reproduce the failed screen before raising resolution at that point."""
    data, _, _ = optimize.basis(rows, parent)
    graph = search.export(parent, trial["point"], trial["terms"])
    terms, point = predict.unpack(graph)
    record = resolution.Audit(data).check(terms, point)
    if record["checks"][0]["audit"] != trial["audit"]:
        raise ValueError("Changed original mesh result")
    if predict.forecast(graph, req) != failed["illustration_only"]:
        raise ValueError("Changed diagnostic waveform")
    if "failure" not in record["audit"]:
        record["max_training_dop853_difference"] = max(
            resolution.check_curve(e, terms, point, record["factor"]) for e in data
        )
    return record


def apply(case: dict, result: dict) -> dict:
    """Only a new passing audit can qualify an existing illustrative curve."""
    if "failure" not in case or "illustration_only" not in case:
        raise ValueError("Expected a retained diagnostic for an excluded endpoint")
    info = result["audit"]
    if "failure" in info:
        return case
    fields = {
        k: v for k, v in case.items() if k not in ("failure", "illustration_only")
    }
    return {
        **fields,
        **case["illustration_only"],
        "training": info["training_nmse"],
        "training_gap": info["grid_difference"],
    }


def run(a):
    """Bind the original primary scores and qualification to separate receipts."""
    decision, assign, jobs, _, fits = joint.read(a)
    issued = sealed_read(a.root / "forecasts.json")
    if issued["source"] != panel.identity() or issued["decisions"] != decision:
        raise ValueError("Changed source or fitted models")
    rows = release.packet(a.public)[1]
    original = ledger._record(a.root / "scores.json", panel.score(issued, rows), False)
    reqs = {r["trajectory_id"]: inputs(r) for r in rows}
    root = a.root.parent / "resolution"
    cold.separate(root, [a.root, a.parents, a.public, a.prior, a.hypothesis])
    config = {"sensitivity_only": True, "primary": original["artifact_sha256"]}
    code = {
        "implementation": content_hash(Path(__file__).read_text()),
        "audit": resolution.identity(),
        "parent": panel.identity(),
    }
    with _lock(root):
        pin = (cold.check_plan if a.verify else locks.pin)(root, config, code)
        cases = deepcopy(original["cases"])
        logs = {}
        for tag, pair in fits.items():
            key = assign[tag]["omitted"]
            retained, parent, _ = jobs[tag]
            for arm, trial in pair.items():
                if "failure" not in trial["audit"] or trial["point"] is None:
                    continue
                failed = issued["records"][key]["arms"][arm]["curve"]
                if "illustration_only" not in failed:
                    continue
                compute = partial(audit, retained, parent, trial, reqs[key], failed)
                plan = content_hash([pin, tag, arm, trial])
                result = ledger._stage(root / tag, arm, plan, compute, not a.verify)
                if a.verify and result != compute():
                    raise ValueError("Mesh probe replay changed")
                logs.setdefault(key, {})[arm] = result
                cases[key][arm] = apply(cases[key][arm], result)
                print(
                    key,
                    arm,
                    result["factor"],
                    result["audit"].get("grid_difference"),
                    result.get("max_training_dop853_difference"),
                    flush=True,
                )
        return ledger._record(
            root / "sensitivity.json",
            {
                "plan": pin,
                **config,
                "history": logs,
                "cases": cases,
                "summary": panel.summarize(cases),
                "paired": panel.paired(cases),
            },
            not a.verify,
        )


if __name__ == "__main__":
    parser = joint.parser()
    parser.add_argument("--verify", action="store_true")
    result = run(parser.parse_args())
    print(result["artifact_sha256"], result["summary"], result["paired"])
