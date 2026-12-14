"""Assess protected refits strictly on the construction fitting rows."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import common_admission as gates
from autoformalism.research import input_revision_metrics as metrics
from autoformalism.research import staged_fitting
from autoformalism.staged_topology import content_hash
from scripts import run_training_route_refit as pilot

fit = pilot.fit


def inspect(e, request: dict, parameters: dict) -> dict:
    """Reintegrate the saved coefficients, including a separate clamped-input check."""
    point = {"parameters": parameters}
    result = e.replay(point)
    if result is None:
        return {
            "replay": False,
            "reasons": point.get("replay_reasons", ["missing fit"]),
        }
    model, replay = result
    channel, driver = request["target"], request["driver"]
    pre = gates.assess(e.contract, e.spec, model, e.train)
    admission = gates.finalize(e.spec, model, e.contract, e.train, pre)
    paired = metrics._paired(
        e.contract,
        e.spec,
        model,
        e.train,
        fit.common.schedule_pairs(e.train, driver),
        replay["curves"],
        driver,
        channel,
    )
    measurements = fit.audit_pairs(e.train, replay["curves"], e.scales)
    for targets in measurements.values():
        for name, row in targets.items():
            for pair in row["pairs"]:
                pair["adequate"] = fit.edits.adequate({"pairs": [pair]}, e.scales[name])
                pair["correct_direction"] = pair["predicted"] * pair["observed"] > 0
    return {
        "replay": True,
        "nmse": replay["nmse"],
        "per_target": replay["per_target"],
        "by_event": {
            c["trajectory_id"]: fit.checks.error([c], e.scales)[0]
            for c in replay["curves"]
        },
        "admission": admission,
        "mechanism_issues": pre["reasons"],
        "paired": paired,
        "all_contrasts": measurements,
        "passed": not admission["reasons"]
        and paired["adequate"]
        and paired["resolved"],
    }


def regressions(before: dict, after: dict, driver: str) -> list:
    """Protect event, target and overall accuracy plus rare-response signs."""
    if not after["replay"]:
        return ["unresolved replay"]
    issues = []
    for key, factor in (
        ("by_event", fit.edits.POLICY["event_loss_factor"]),
        ("per_target", fit.PER_TARGET),
    ):
        for name, value in before[key].items():
            if after[key][name] > factor * value + 1e-12:
                issues.append(f"{key}/{name}")
    if after["nmse"] > fit.TOTAL * before["nmse"] + 1e-12:
        issues.append("overall")
    for name, record in before["all_contrasts"][driver].items():
        trial = after["all_contrasts"][driver][name]
        for a, b in zip(record["pairs"], trial["pairs"], strict=True):
            if a["correct_direction"] and not b["correct_direction"]:
                issues.append(f"lost_direction/{name}")
            if a["adequate"] and not b["adequate"]:
                issues.append(f"lost_response/{name}")
    return issues


def assess_arm(e, request, before, attempts):
    """Agreement requires two successful stops with matching retained points."""
    if set(attempts) != set(fit.STARTS):
        raise ValueError("Missing alternate start")
    results = {}
    for key, shot in attempts.items():
        item = inspect(e, request, shot["parameters"])
        terminal = shot["terminal"]
        matches = False
        stop_metrics = None
        if terminal and item["replay"] and shot["success"]:
            x = e.vector(shot["parameters"])
            delta = np.abs(e.vector(terminal) - x) / np.maximum(np.abs(x), e.units)
            endpoint = e.replay({"parameters": terminal})
            if endpoint:
                matches = bool(np.max(delta) <= 1e-6)
                target = request["target"]
                stop_metrics = {
                    "nmse": endpoint[1]["nmse"],
                    "metrics": fit.edits.contrasts(
                        fit.common.schedule_pairs(e.train, request["driver"]),
                        endpoint[1]["curves"],
                        e.scales,
                    )[target],
                }
        status = {
            "stop": shot["stop"]
            if shot["success"] or shot["stop"] == "budget"
            else "solver_limit",
            "solver_message": shot["stop"],
            "terminal_matches": matches,
            "terminal_replay": stop_metrics,
            "training_nmse": item.get("nmse"),
            "calls": shot["calls"],
            "jacobians": shot["jacobians"],
            "budget": shot["budget"],
        }
        results[key] = item | {
            "attempt": status,
            "regressions": regressions(before, item, request["driver"]),
        }
    settled = staged_fitting._settled(
        {"attempts": [v["attempt"] for v in results.values()]}
    )
    usable = settled and all(
        not b["mechanism_issues"] and not b["regressions"] for b in results.values()
    )
    return {
        "branches": results,
        "paired_stop": settled,
        "usable": usable,
        "recovered": usable and all(b["passed"] for b in results.values()),
    }


def decision(request, route, arms):
    """Issue training feedback only for structural gaps or repeated failed responses."""
    if set(arms) != set(fit.ARMS):
        raise ValueError("Incomplete policy comparison")
    choices = [key for key, a in arms.items() if a["recovered"]]
    selected = None
    if choices:
        selected = min(
            choices,
            key=lambda key: max(b["nmse"] for b in arms[key]["branches"].values()),
        )
        status = "recovered"
    elif route == "absent":
        status = "missing_target_route"
    elif not all(a["paired_stop"] for a in arms.values()):
        status = "unresolved_numerics"
    elif any(
        b["paired"]["adequate"] for a in arms.values() for b in a["branches"].values()
    ):
        status = "mixed_or_regressed"
    elif any(
        b["mechanism_issues"] for a in arms.values() for b in a["branches"].values()
    ):
        status = "unresolved_mechanism"
    else:
        status = "persistent_disagreement"
    evidence = {}
    for policy, arm in arms.items():
        for label, b in arm["branches"].items():
            evidence[f"{policy}/{label}"] = [
                {
                    k: p[k]
                    for k in (
                        "on",
                        "off",
                        "peak_time",
                        "observed",
                        "predicted",
                        "rms",
                        "rmse",
                        "adequate",
                    )
                }
                for p in b.get("paired", {}).get("pairs", [])
            ]
    request_edit = status in ("missing_target_route", "persistent_disagreement")
    message = None
    if request_edit:
        p = request["pairs"][0]
        direction = (
            "No directed path reaches the target. Propose a route."
            if route == "absent"
            else "Both starts still miss the response. Review the coupling."
        )
        message = (
            f"With {request['driver']} changed, {request['target']} differed by "
            f"{p['observed']:+.3g} at time {p['peak_time']:g} on the training pair. "
            f"{direction} Preserve responses to other inputs and required pathways. "
            "Recheck the full matched interval."
        )
    return {
        "status": status,
        "retain": "original" if selected is None else selected,
        "review_equations": request_edit,
        "driver": request["driver"],
        "target": request["target"],
        "route": route,
        "comparisons": evidence,
        "feedback": message,
        "scope": "Training evidence only. One exposure cannot identify a causal law.",
    }


def _assess(contract, spec, train, audit, saved):
    obj, starts, request = fit.prepare(contract, spec, train)
    if starts != saved["starts"] or request != saved["focus"]:
        raise ValueError("Changed starting values or detected comparison")
    e = obj.e
    before = inspect(e, request, spec["formula"]["parameters"])
    if not before["replay"] or before["admission"] != audit:
        raise ValueError("Archived control differs on replay")
    source, target = request["driver"], request["target"]
    direct = source in spec["graph"]["sources"][target]
    reach = (
        target
        in fit.common.inventory(spec, train)["inputs"][source]["reachable_targets"]
    )
    route = "direct" if direct else "indirect" if reach else "absent"
    arms = {k: assess_arm(e, request, before, v) for k, v in saved["trials"].items()}
    return {
        "focus": request,
        "original": before,
        "arms": arms,
        "feedback": decision(request, route, arms),
    }


def _job(args):
    root, pin, key, case = args
    return key, pilot.cache.checkpoint(
        root / "reviews", key, content_hash([pin, key]), partial(_assess, *case)
    )


def run(root: Path, workers: int) -> dict:
    """Check all frozen starts before generating numerical feedback."""
    saved = pilot.run(root, workers)
    with _lock(root):
        contract, rows, parents = pilot.intake()
        identity = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                Path(gates.__file__),
                Path(metrics.__file__),
                Path(staged_fitting.__file__),
            )
        }
        pin = sealed_write(
            root / "assessment-plan.json",
            {"fits": saved["artifact_sha256"], "code": identity},
        )
        jobs = [
            (
                root,
                pin["artifact_sha256"],
                key,
                (contract, spec, rows, audit, saved["records"][key]),
            )
            for key, (spec, audit) in parents.items()
        ]
        with ProcessPoolExecutor(workers) as pool:
            data = dict(pool.map(_job, jobs))
        return sealed_write(
            root / "summary.json", {"plan": pin["artifact_sha256"], "models": data}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=pilot.ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    result = run(args.root, args.workers)
    for key, value in result["models"].items():
        d = value["feedback"]
        print(key, d["route"], d["status"], d["retain"])
    print(result["artifact_sha256"])
