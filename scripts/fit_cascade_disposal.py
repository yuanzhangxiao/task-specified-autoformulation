"""Isolate disposal downstream of the two-peak insulin fits on sealed training rows."""

from __future__ import annotations

import argparse
import hashlib
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.research import cascade_disposal as model
from autoformalism.research import discovery_checks as checks
from autoformalism.research import feasible_readout
from autoformalism.research import input_revision_metrics as metrics
from autoformalism.research import multifeature_assessment as features
from autoformalism.research.revision_feasibility import removals
from scripts import assess_double_peak as peaks
from scripts import run_double_peak as f
from scripts.run_revision_search import prepare

SOURCE = "bdf50fc8f8032c676d72670704c6fef2b9bd51d953c1ac92f3069224a1d73c43"
ROOT = Path("output/orion-cascade-disposal-20261214-v2")
STARTS = {"Cascade A": "retained", "Cascade B": "slower"}
PARENT = "D-33"


def inputs():
    """Bind the upstream identities and reject any panel drift."""
    case, _ = f.intake()
    src = f.sealed_read(f.ROOT / "summary.json")
    if src["artifact_sha256"] != SOURCE:
        raise ValueError("Unrecognized double-peak receipt")
    panels = src["display"]
    keys = case[1]["fit_ids"]
    if (
        len(keys) != 12
        or len(set(keys)) != 12
        or not all(k.startswith("train_") for k in keys)
        or any([c["trajectory_id"] for c in panel] != keys for panel in panels.values())
    ):
        raise ValueError("Different fitting panel")
    joint = src["models"]["meal3"]["modes"]["joint"]
    if joint["issues"]:
        raise ValueError("Expected two qualified cascade starts")
    child = f.dp.edit(case, "meal3")
    jobs = {PARENT: (case[0], case[1]["fit"]["parameters"])}
    for name, start in STARTS.items():
        jobs[name] = (child[0], joint["branches"][start]["parameters"])
    return panels, jobs, f.setup(case).meals


def budgets(parent, current, scales) -> np.ndarray:
    """Residual budget for U under the original 10% per-event total error cap."""
    result = []
    for old, row in zip(parent, current, strict=True):
        if any(old[k] != row[k] for k in ("observed", "trajectory_id", "time")):
            raise ValueError("Different training observations")
        _, scores = checks.error([row], scales)
        result.append(
            3 * 1.1 * checks.error([old], scales)[0] - scores["Gp"] - scores["I"]
        )
    return np.asarray(result)


def review(e, best, item, parent, current, meals):
    """Independently replay the whole graph, including the unchanged upstream paths."""
    e.set_resolution(8)
    point = {"parameters": best["parameters"]}
    outcome = e.replay(point)
    if outcome is None:
        return {"issues": point["replay_reasons"], "curves": []}
    fit, replay = outcome
    curves = replay["curves"]
    same = max(
        float(np.max(np.abs(np.subtract(x["predicted"][k], y["predicted"][k]))))
        for x, y in zip(curves, current, strict=True)
        for k in ("Gp", "I")
    )
    if same > 1e-8 or abs(replay["per_target"]["U"] - best["nmse"]) > 1e-9:
        raise ValueError("Profile and full rollout differ")
    audit = checks.training_checks(e.contract, e.spec, fit, e.train)
    measured = metrics.measure(
        e.contract, e.spec, fit["parameters"], e.train, item, substeps=8
    )
    issues = list(audit["reasons"])
    if measured["reasons"] or not all(
        measured[k] for k in ("effective", "adequate", "resolved")
    ):
        issues.append("infusion")
    baseline, targets = checks.error(parent, e.scales)
    original = {c["trajectory_id"]: checks.error([c], e.scales)[0] for c in parent}
    if any(v > 1.1 * original[k] + 1e-8 for k, v in measured["by_event"].items()):
        issues.append("event")
    if any(v > 1.1 * targets[k] + 1e-8 for k, v in replay["per_target"].items()):
        issues.append("per_target")
    if replay["nmse"] > 1.01 * baseline + 1e-10:
        issues.append("total")
    if current is not parent:
        shape = features.audit(meals, curves, baseline, replay["nmse"])
        issues.extend(shape["issues"])
        if any(v["issues"] for v in peaks.comparisons(meals, curves).values()):
            issues.append("landmarks")
    return {
        "issues": sorted(set(issues)),
        "curves": curves,
        "nmse": replay["nmse"],
        "per_target": replay["per_target"],
        "upstream_gap": same,
        "event_targets": measured["event_targets"],
        "grid_gap": replay["features"]["grid_gap"],
        "minima": measured["minima"],
        "audit": audit,
        "fit": fit,
        "spec": e.spec,
        "infusion": {k: measured[k] for k in ("adequate", "resolved", "effective")},
    }


def trial(job, family, extra, parent, current, meals):
    """Apply identical schedule, fitting, and replay policies to each comparator."""
    data, frozen = job
    e = model.engine(data, family, 16)
    caps = budgets(parent, current, e.scales)
    result = model.sweep(e, extra, frozen, family, caps)
    if result["best"]:
        result["review"] = review(e, result["best"], data[1], parent, current, meals)
    return result


def choose(results: dict, *, require_agreement: bool = True) -> str | None:
    """Compare cleared proposals by worst training U across both frozen solutions."""
    choices = []
    for family, panel in results.items():
        if family == "original":
            continue
        attempts = [panel[k].get("review", {}) for k in STARTS]
        if any(b.get("issues") != [] for b in attempts):
            continue
        a, b = sorted(r["nmse"] for r in attempts)
        if (require_agreement and b > 1.05 * a) or any(
            r["per_target"]["U"]
            >= results["original"][k]["profile"][0]["unrestricted_nmse"]
            for k, r in zip(STARTS, attempts, strict=True)
        ):
            continue
        choices.append((max(r["per_target"]["U"] for r in attempts), family))
    return min(choices)[1] if choices else None


def run(root: Path) -> dict:
    """Resume one sealed comparison per family and frozen parent."""
    panels, jobs, meals = inputs()
    extra = removals(prepare(*jobs[PARENT][0], 100))
    with f._lock(root):
        code = f.identity() | {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                *(
                    Path(m.__file__)
                    for m in (model, checks, feasible_readout, metrics, features, peaks)
                ),
            )
        }
        plan = f.sealed_write(
            root / "plan.json",
            {
                "source": SOURCE,
                "code": code,
                "jobs": f.content_hash(jobs),
                "fit_ids": [c["trajectory_id"] for c in panels[PARENT]],
                "lags": list(model.LAGS),
                "families": list(model.FAMILIES),
                "removals": [r.trajectory_id for r in extra],
            },
        )
        results = {}
        for family in model.FAMILIES:
            panel = results[family] = {}
            for name, job in jobs.items():
                key = family + "-" + name.replace(" ", "-")
                row = f.checkpoint(
                    root / "trials",
                    key,
                    f.content_hash([plan, key]),
                    partial(
                        trial, job, family, extra, panels[PARENT], panels[name], meals
                    ),
                )
                review = row.get("review", {})
                review.pop("curves", None)
                panel[name] = row
                print(
                    key,
                    review.get("per_target", {}).get("U"),
                    review.get("issues"),
                    flush=True,
                )
        candidate = choose(results)
        diagnostic = candidate or choose(results, require_agreement=False)
        display = dict(panels)
        if diagnostic:
            for name in STARTS:
                key = diagnostic + "-" + name.replace(" ", "-")
                receipt = f.sealed_read(root / "trials" / f"{key}.json")
                display[name.replace("Cascade", "Repaired")] = receipt["result"][
                    "review"
                ]["curves"]
        return f.sealed_write(
            root / "summary.json",
            {
                "plan": plan["artifact_sha256"],
                "results": results,
                "training_candidate": candidate,
                "display_probe": diagnostic,
                "display": display,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    output = run(parser.parse_args().root)
    print(output["training_candidate"], output["artifact_sha256"])
