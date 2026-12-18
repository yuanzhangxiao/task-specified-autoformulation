"""Confirm a restricted response revision on the current training complement.

No archived models, held-out trajectories, task names or reviewer decisions are
accepted here. Every numerical continuation starts from a nominated restriction
and is checked against that restriction and the original fitted parent.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from math import isfinite
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import candidate_fitting as fit
from autoformalism.research import integrated_forecast as forecast
from autoformalism.research import intervention_guards as guards
from autoformalism.research.discovery_checks import directed_peak
from autoformalism.staged_topology import content_hash
from scripts import continue_guarded_response as release
from scripts import forecast_acceptance, forecast_domain, response_trials
from scripts import run_joint_rehearsal as study

POLICY = {
    "protocol": "protected-response-1",
    "starts": 2,
    "calls_per_start": study.POLICY["calls"],
    "retry_calls_per_start": study.POLICY["retry_ceiling"],
    "grid": response_trials.POLICY["steps"][-1],
    "retry_factor": 2,
    "protection": "effects",
    "limits": "intersect original and restricted allowances",
    "directions": "preserve audited local hypotheses on isolated gains only",
    "conditional_peak_fraction": guards.KEEP,
    "reserve": guards.RESERVE,
    "selection": "one restricted winner per training complement",
}


def _agreed(attempts: list[dict], budget: int) -> bool:
    """A feasible saved vector cannot stand in for two confirmed optima."""
    if len(attempts) != 2 or [a["start"] for a in attempts] != [0, 1]:
        raise ValueError("Expected two ordered starts")
    if any(not 0 <= a["shot"]["calls"] <= budget for a in attempts):
        raise ValueError("Protected fit exceeded its budget")
    for a in attempts:
        if a["violations"] or not a["terminal_matches"] or not a.get("report"):
            return False
        if any(
            a.get(k) is None or not isfinite(a[k])
            for k in ("training_nmse", "objective", "score")
        ):
            return False
        if (
            a["report"]["fit"]["parameters"] != a["shot"]["parameters"]
            or not a["shot"]["terminal_matches"]
            or a["interval"]["reasons"]
            or a["report"]["response_shape"]["status"] != "adequate"
        ):
            return False
    return release._summarize(attempts)["agreement"]


def _summary(attempts: list[dict], budget: int, steps: int) -> dict:
    return {
        "steps": steps,
        "agreement": _agreed(attempts, budget),
        "calls": sum(a["shot"]["calls"] for a in attempts),
        "attempts": [
            {
                n: a.get(n)
                for n in (
                    "start",
                    "initial",
                    "training_nmse",
                    "terminal_matches",
                    "violations",
                    "direction_bounds",
                    "objective",
                    "score",
                    "free",
                )
            }
            | {"calls": a["shot"]["calls"], "stop": a["shot"]["stop"]}
            for a in attempts
        ],
    }


def _effects(engine, ref: dict, final: dict) -> list[dict]:
    """Compare signed intervention peaks in original target units."""
    results = []
    for driver, target, sign, events in guards._effects(engine, ref):
        retained = final["audit"]["features"]["remove_" + driver]
        for event, before in sorted(events.items()):
            initial = directed_peak(before, sign)
            after = directed_peak(retained[event], sign)
            results.append(
                {
                    "driver": driver,
                    "target": target,
                    "sign": sign,
                    "event": event,
                    "reference": initial,
                    "retained": after,
                    "ratio": after / initial,
                }
            )
    return results


def _engine(contract, spec, train, seed, steps):
    e = fit._Engine(
        contract, spec, train, fit.analyze_support(contract, spec, train), seed
    )
    e.guarded = True
    e.set_resolution(steps)
    return e


def _validate_reference(e, shot: dict, pair: dict) -> list[str]:
    params = e.spec["formula"]["parameters"]
    replay = e.replay({"parameters": params})
    if replay is None:
        return ["invalid restricted replay"]
    measured = replay[1]
    if (
        measured["nmse"] != shot["nmse"]
        or response_trials._trace(measured["curves"], pair) != shot["trace"]
    ):
        raise ValueError("Restricted winner differs from its training evidence")
    ref = release._check(e, params)
    problems = [*ref["reasons"], *release.guarded_fit.check(e, params)["reasons"]]
    if ref["response_shape"]["status"] != "adequate":
        problems.append("unresolved required response")
    if not problems:
        try:
            guards.bounds(e, ref)
            guards.Removals(e, ref)
        except ValueError as err:
            problems.append(str(err))
    return problems


def _continue(args):
    return release.continue_start(*args[0], **args[1])


def _search(
    directory: Path, pin: str, packet: dict, spec: dict, parent: tuple, seed: int
):
    """Use independent start checkpoints. Retry once on the finer grid."""
    records = []
    warm = [None, None]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for stage, budget in enumerate(
            (POLICY["calls_per_start"], POLICY["retry_calls_per_start"])
        ):
            steps = POLICY["grid"] * POLICY["retry_factor"] ** stage
            jobs = [
                (
                    (
                        directory,
                        pin,
                        packet["contract"],
                        packet["train"],
                        spec,
                        POLICY["grid"],
                        i,
                        budget,
                        steps,
                        start,
                    ),
                    {
                        "protection": POLICY["protection"],
                        "parent": parent,
                        "seed": seed,
                    },
                )
                for i, start in enumerate(warm)
            ]
            attempts = list(pool.map(_continue, jobs))
            summary = _summary(attempts, budget, steps)
            sealed_write(directory / f"stage-{stage}.json", {"pin": pin, **summary})
            records.append(summary)
            if summary["agreement"]:
                break
            warm = [
                a["shot"]["parameters"] if not a["violations"] else None
                for a in attempts
            ]
            if warm[0] == warm[1]:
                warm = [None, None]
    return records, attempts


def _finish(e, attempts: list, proof: dict) -> tuple[dict, dict]:
    """Restore the normal fitting receipt including independent sensitivity checks."""
    rows = [a | {"stage": "protected", "calls": a["shot"]["calls"]} for a in attempts]
    best = min(rows, key=lambda a: (a["training_nmse"], a["start"]))
    record = {
        "attempts": rows,
        "protocol": fit.PROTOCOL,
        "guarded": True,
        "structural_error": proof,
        "input_sha256": content_hash(
            [{"required_inputs": [], **e.contract}, e.spec, e.train]
        ),
    }
    result = fit._finish(
        record, e, best | {"parameters": best["shot"]["parameters"]}, True
    )
    return result, best


def confirm(
    root: Path, pin: str, packet: dict, chosen: tuple, source: tuple, pair: dict
) -> tuple:
    """Continue exactly one training-nominated arm. Do not alter public requirements."""
    _, label, arm, shot = chosen
    spec = arm["spec"] | {
        "formula": arm["spec"]["formula"] | {"parameters": shot["shot"]["parameters"]}
    }
    original, parent = source
    c, train = packet["contract"], packet["train"]
    seed = parent["seed"]
    audit = {
        "parent": label,
        "form": arm["name"],
        "spec": spec,
        "status": "restricted_only",
        "action": "retain_restricted_for_diagnosis",
        "stages": [],
        "reasons": [],
    }
    if (
        not arm.get("passed")
        or arm["starts"][arm["best"]] != shot
        or parent["input_sha256"]
        != content_hash([{"required_inputs": [], **c}, original, train])
    ):
        raise ValueError("Unverified nomination or mismatched training parent")
    proof = fit._diagnose(c, spec, train)
    if proof["mean_excluded"]:
        return audit | {
            "action": "revise_equations_or_initialization",
            "reasons": ["mean excluded"],
            "proof": proof,
        }, None
    e = _engine(c, spec, train, seed, POLICY["grid"])
    issues = _validate_reference(e, shot, pair)
    if issues:
        return audit | {"reasons": issues}, None
    stages, attempts = _search(
        root / "protected", pin, packet, spec, (original, parent["fit"]), seed
    )
    audit.update(stages=stages, search_calls=sum(s["calls"] for s in stages))
    if not stages[-1]["agreement"]:
        return audit | {"reasons": ["unresolved protected continuation"]}, None
    result, best = _finish(e, attempts, proof)
    terminal = result["fit"]
    checks = forecast.admit(c, train, spec, result)
    decision = result["decision"]
    row = {
        "action": decision["action"],
        "reasons": decision["reasons"],
        "numerical_agreement": result["numerical_agreement"],
        "admission": checks,
        "nmse": result["nmse"],
    }
    warning = forecast_acceptance._eligible(row)
    if warning:
        checks = forecast_acceptance.check(packet["responses"], spec, train, result)
    elif not checks:
        checks = study.engine.joint_construction.check(
            packet["responses"], spec, train, result
        )
    response = best["report"]["response_shape"]
    match = [
        x
        for x in response["pairs"]
        if all(x[n] == pair[n] for n in ("on", "off", "driver", "target", "start"))
    ]
    if len(match) != 1 or not match[0]["adequate"]:
        checks.append("required contrast not confirmed")
    domain = forecast_domain.check(c, spec, terminal, train)
    if domain:
        checks.append("between-sample domain")
    audit.update(
        status="protected_agreement",
        row=row,
        action=row["action"],
        information=result["information"],
        persistent=decision.get("persistent", []),
        response=match[0] if len(match) == 1 else None,
        trace=response_trials._trace(result["curves"], pair),
        effects=_effects(e, best["reference"], best["report"]),
        domain=domain,
        reasons=sorted(set(checks)),
    )
    if checks:
        return audit, None
    signals = [forecast.inputs(r) for r in train]
    model = {
        "id": "response",
        "status": "selected",
        "guarded": True,
        "spec": spec,
        "fit": terminal,
        "contract": c,
        "pin": pin,
        "layout": {k: sorted(v) for k, v in signals[0].items() if k != "time"},
    }
    model["artifact_sha256"] = content_hash(model)
    if forecast.predict(model, signals) != [r["predicted"] for r in result["curves"]]:
        raise ValueError("Protected forecast changed on initial-only replay")
    return audit, {
        "route": "warning" if warning else "original",
        "model": model,
        "warnings": audit["persistent"],
        "recovered": True,
    }
