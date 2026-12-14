"""Replay the training trials, including failed searches, at original resolution."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from autoformalism.research import multifeature_assessment as audit
from autoformalism.research import trajectory_function_fitting as tf
from scripts import assess_local_peak as verify
from scripts import polish_double_peak, probe_double_peak, protect_double_peak
from scripts import run_double_peak as f


def comparisons(meals, curves):
    """Score all matched meals on either clock, including shifted onsets."""
    by_key = {row["trajectory_id"]: row for row in curves}
    scores = {}
    for meal in meals:
        y = np.array(by_key[meal.key]["predicted"]["I"][-len(meal.time) :])
        result = f.dp.compare(meal, y)
        result["peaks"] = find_peaks(y, prominence=f.dp.MIN_DROP)[0].tolist()
        if len(result["peaks"]) > 2 and "additional_peaks" not in result["issues"]:
            result["issues"].append("additional_peaks")
        scores[meal.key] = result
    return scores


def gate(report, factor=None):
    """Keep the previous protection rules and add a paired landmark audit."""
    issues = []
    if not report["paired_stop"] or set(report["branches"]) != set(f.STARTS):
        issues.append("unsettled")
    for row in report["branches"].values():
        if not row["passed"] or row["regressions"] != [] or not row.get("shape"):
            issues.append("replay_or_event")
        if not row.get("shape"):
            continue
        issues.extend(row["shape"]["issues"])
        if not row["pairs"] or any(k["issues"] for k in row["pairs"].values()):
            issues.append("dip_or_peak")
        if factor and any(loss > factor + 1e-8 for loss in row["loss_ratio"].values()):
            issues.append("target")
    return sorted(set(issues))


def mechanism(m, params, pairs):
    """Remove each component in turn at fixed coefficients, with feedback intact."""
    e = m.e
    flow = tf._Rollout(e.graph, e.formula, e.names, tf.replay_grid(e.substeps)[1])
    records = [
        flow.record(next(r for r in e.rows if r.trajectory_id == meal.key))
        for meal in m.meals
    ]
    result = {}
    for label, off in {
        "full": [],
        "no_transient": [0, 1],
        "no_product": [1],
        "no_sustained": [2, 3],
        "no_square": [3],
    }.items():
        p = params | {f"shapeGain{i}": 0.0 for i in off}
        try:
            predictions = flow.run(records, e.vector(p))
        except ArithmeticError:
            result[label] = {"failed": True}
            continue
        result[label] = {}
        for meal, (values, _) in zip(m.meals, predictions, strict=True):
            y = values[m.channel, -len(meal.time) :]
            entry = f.dp.compare(meal, y)
            if label == "full" and not np.allclose(
                entry["on_observed_clock"],
                pairs[meal.key]["on_observed_clock"],
                atol=1e-7,
                rtol=0,
            ):
                raise ValueError("Different mechanism replay")
            result[label][meal.key] = entry
    return result


def assess(case, family, trials):
    """Test steady endpoints and independent full-graph replays separately."""
    reference = list(f.original._curves(case, case[1]["fit"]["parameters"]).values())
    child = f.dp.edit(case, family)
    inputs, prior = child
    m = f.setup(child)
    diff = f.parent.nested(m, reference)
    _, base = m.e.replay({"parameters": prior["fit"]["parameters"]})
    out = {"nested_max": diff, "formula": m.e.formula["equations"], "modes": {}}
    for mode, shots in trials.items():
        attempts = {}
        for key, t in shots.items():
            terminal = None
            if t["success"] and t.get("terminal"):
                terminal = {"parameters": t["terminal"]}
                m.e.replay(terminal)
            attempts[key] = t | {
                "terminal": terminal,
                "stop": t["stop"] if terminal else "solver_limit",
            }
        report = verify._review(inputs, prior, attempts)
        report["timing_only"] = report.pop("supported")
        for key, b in report["branches"].items():
            trial = shots[key]
            b.update(solver=trial["stop"], parameters=trial["parameters"])
            if b.get("nmse") is None:
                continue
            _, data = m.e.replay({"parameters": trial["parameters"]})
            curves = data["curves"]
            b["per_target"] = data["per_target"]
            b["loss_ratio"] = {
                k: v / base["per_target"][k] for k, v in data["per_target"].items()
            }
            b["shape"] = audit.audit(m.meals, curves, base["nmse"], data["nmse"])
            b["pairs"] = comparisons(m.meals, curves)
            b["all_insulin_rmse"] = {
                row["trajectory_id"]: float(
                    np.sqrt(
                        np.mean(
                            np.subtract(
                                row["predicted"]["I"][1:], row["observed"]["I"][1:]
                            )
                            ** 2
                        )
                    )
                )
                for row in curves
            }
            if family == "meal3" and mode != "capacity":
                b["removal_diagnostic"] = mechanism(m, trial["parameters"], b["pairs"])
        report["issues"] = gate(
            report,
            {k: v + 0.001 for k, v in protect_double_peak.TARGETS.items()}.get(mode),
        )
        if mode == "capacity":
            report["issues"].append("diagnostic_only")
        out["modes"][mode] = report
    return out


def _job(args):
    root, plan, case, family, trials = args
    record = f.checkpoint(
        root / "checks",
        family,
        f.content_hash([plan, family, trials]),
        partial(assess, case, family, trials),
    )
    return family, record


def feedback(models):
    """A request for review is deliberately separate from model selection."""
    passing = {}
    removal_evidence = {}
    for family, report in models.items():
        for mode, comparison in report["modes"].items():
            if comparison["issues"]:
                continue
            worst = {
                target: max(
                    b["loss_ratio"][target] for b in comparison["branches"].values()
                )
                for target in ("Gp", "I", "U")
            }
            label = f"{family}-{mode}"
            passing[label] = worst
            by_start = [
                b.get("removal_diagnostic", {}) for b in comparison["branches"].values()
            ]
            repeated = {}
            for removal in sorted(
                set.intersection(*(set(d) for d in by_start)) - {"full"}
            ):
                if any(d[removal].get("failed") for d in by_start):
                    continue
                lost = [
                    {
                        k
                        for k, r in d[removal].items()
                        if r["issues"] and not d["full"][k]["issues"]
                    }
                    for d in by_start
                ]
                common = sorted(set.intersection(*lost))
                if common:
                    repeated[removal] = common
            removal_evidence[label] = repeated
    return {
        "qualified_for_shape_review": passing,
        "within_ten_percent_each_target": [
            k for k, v in passing.items() if max(v.values()) <= 1.1 + 1e-8
        ],
        "fixed_coefficient_losses_both_starts": removal_evidence,
        "target_regressions_over_ten_percent": {
            k: sorted(t for t, ratio in v.items() if ratio > 1.1 + 1e-8)
            for k, v in passing.items()
        },
        "replace_parent": False,
        "scope": "Retrospective training diagnostics only",
    }


def run(root: Path, workers: int):
    first = polish_double_peak.run(root, workers)
    probes = probe_double_peak.run(root, workers)
    guards = protect_double_peak.run(root, workers)
    case, _ = f.intake()
    with f._lock(root):
        plan = f.sealed_write(
            root / "review-plan.json",
            {
                "sources": [r["artifact_sha256"] for r in (first, probes, guards)],
                "assessment": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
        )
        jobs = []
        for family in f.dp.FAMILIES:
            trials = {
                k: {s: r["fits"][family + "-" + s] for s in f.STARTS}
                for k, r in (("joint", first), ("capacity", probes))
            }
            if family == "meal3":
                for mode in protect_double_peak.TARGETS:
                    trials[mode] = {s: guards["fits"][mode + "-" + s] for s in f.STARTS}
            jobs.append((root, plan, case, family, trials))
        with ProcessPoolExecutor(workers) as pool:
            models = dict(pool.map(_job, jobs))
        model = f.setup(case)
        _, base = model.e.replay({"parameters": case[1]["fit"]["parameters"]})
        display = {"D-33": base.pop("curves")}
        base["pairs"] = comparisons(model.meals, display["D-33"])
        selected = f.dp.edit(case, "meal3")
        for start in f.STARTS:
            b = models["meal3"]["modes"]["joint"]["branches"][start]
            display["Cascade " + ("A" if start == "retained" else "B")] = list(
                f.original._curves(selected, b["parameters"]).values()
            )
        extra = {}
        for mode in ("paired", "ten", "one", "strict"):
            branch = models["meal3"]["modes"][mode]["branches"]
            if all(b.get("shape") for b in branch.values()):
                extra[mode] = {"D-33": display["D-33"]}
                for start, b in branch.items():
                    label = "Cascade " + ("A" if start == "retained" else "B")
                    extra[mode][label] = list(
                        f.original._curves(selected, b["parameters"]).values()
                    )
        return f.sealed_write(
            root / "summary.json",
            {
                "plan": plan["artifact_sha256"],
                "base": base,
                "models": models,
                "feedback": feedback(models),
                "display": display,
                "alternative_displays": extra,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=f.ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    summary = run(args.root, args.workers)
    print(summary["artifact_sha256"], summary["feedback"])
