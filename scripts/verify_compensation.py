"""Independent replay and admission of proposed multi-output training edits."""

from __future__ import annotations

from functools import partial
from pathlib import Path

from autoformalism.research import (
    integrated_specification,
    joint_construction,
)
from autoformalism.staged_topology import content_hash
from scripts import (
    compensating_paths as paths,
)
from scripts import (
    forecast_acceptance,
    forecast_domain,
)
from scripts import (
    protected_response as protected,
)

check = protected.release
fit = protected.fit


def _inspect(e, refs, evidence, before, shot, start):
    """Require a genuine terminal replay. Use the original protections as well."""
    record = {
        "shot": shot,
        "start": start,
        "steps": e.substeps,
        "initial": shot.get("initial"),
        "terminal_matches": False,
    }
    if not shot["success"]:
        return record | {"violations": [shot["reason"]]}
    pick = evidence["nomination"]
    source = evidence["diagnostics"][pick["index"]]
    pair = source["pair"]
    params = shot["parameters"]
    replay = e.replay({"parameters": params})
    if replay is None:
        return record | {"violations": ["failed numerical replay"]}
    fitted, audit = replay
    curves = {r["trajectory_id"]: r for r in audit["curves"]}
    if curves.keys() != before.keys() or any(
        before[k] != curves[k] for k in before if k != pair["on"]
    ):
        return record | {"violations": ["changed an unexposed event"]}
    trial = fit._describe(e, fitted, audit)
    trial["response_shape"] = check.response_shape.assess(trial, audit["curves"])
    interval = check.guarded_fit.check(e, params)
    violations = list(interval["reasons"]) + trial["reasons"]
    for ref in refs:
        if "response_shape" in ref:
            violations.extend(check._losses(ref, trial))
            violations.extend(check.guards.losses(e, ref, trial))
        else:
            violations.extend(check.fit_protection.violations(ref, trial))
    if trial["response_shape"]["status"] != "adequate":
        violations.append("required response unresolved")
    shape = check._phase_pairs(trial)[
        tuple(pair[k] for k in ("on", "off", "target", "driver", "start"))
    ]
    phases, _, changes = paths.limits(refs, pair, source["channels"], e)
    if (
        not shape["adequate"]
        or shape["phase_errors"]["peak"]["rmse"] ** 2 > phases["peak"]
    ):
        violations.append("focal peak")
    scores = paths.paired_levels.assess(audit["curves"], pair)
    for k, v in scores.items():
        if v["change_rmse"] ** 2 > changes[k]:
            violations.append("difference/" + k)
    loss = paths.loss(scores, e.scales)
    return record | {
        "terminal_matches": fitted["parameters"] == params,
        "score": loss,
        "objective": loss,
        "training_nmse": trial["nmse"],
        "channels": scores,
        "interval": interval,
        "report": trial,
        "collateral": paths.collateral(source["channels"], scores, e.scales),
        "violations": sorted(set(violations)),
        "unchanged_events": len(curves) - 1,
    }


def _agreement(rows: list) -> bool:
    """Compare final solutions from two distinct starts, including paired loss."""
    return bool(
        len(rows) == 2
        and rows[0]["initial"] != rows[1]["initial"]
        and all(
            0 <= r["shot"]["calls"] <= paths.POLICY["calls_per_start"] for r in rows
        )
        and fit._agreement(rows, 2)
    )


def _test(root: Path, pin: str, e, refs, evidence, before, arm, extension=None):
    rows = []
    for start in range(paths.POLICY["starts"]):
        tag = f"{arm}-{start}"
        shot = check.checkpoint(
            root,
            tag,
            pin,
            partial(
                paths.solve,
                e,
                refs,
                evidence,
                arm != "focal",
                start,
                protect_all=arm in ("protected", "shared_filter"),
                extension=extension,
            ),
        )
        replay = check.checkpoint(
            root,
            tag + "-replay",
            content_hash([pin, shot]),
            partial(_inspect, e, refs, evidence, before, shot, start),
        )
        rows.append(replay)
    agreed = _agreement(rows)
    out = {
        "agreement": agreed,
        "extension": extension,
        "calls": sum(row["shot"]["calls"] for row in rows),
        "attempts": [
            {k: v for k, v in row.items() if k not in ("report", "interval", "initial")}
            for row in rows
        ],
    }
    if agreed:
        out["best"] = min(
            rows, key=lambda r: (r["objective"], r["training_nmse"], r["start"])
        )["start"]
    return out, rows


def _accept(e, rows, proof, pin):
    """Apply the normal training admission, independent domain and forecast replay."""
    winner = min(rows, key=lambda r: (r["objective"], r["training_nmse"], r["start"]))
    c, spec, train = e.contract, e.spec, e.train
    record = {
        "attempts": [
            r | {"calls": r["shot"]["calls"], "stage": "paired"} for r in rows
        ],
        "protocol": fit.PROTOCOL,
        "guarded": True,
        "structural_error": proof,
        "input_sha256": content_hash([{"required_inputs": [], **c}, spec, train]),
    }
    result = fit._finish(
        record,
        e,
        winner | {"parameters": winner["shot"]["parameters"], "stage": "paired"},
        True,
    )
    decision = result["decision"]
    errors = protected.forecast.admit(c, train, spec, result)
    entry = {
        "admission": errors,
        "action": decision["action"],
        "reasons": decision["reasons"],
        "numerical_agreement": result["numerical_agreement"],
    }
    request = joint_construction.requests(
        c, train, integrated_specification.assess(c, train)
    )
    if forecast_acceptance._eligible(entry):
        errors = forecast_acceptance.check(request, spec, train, result)
    elif not errors:
        errors = joint_construction.check(request, spec, train, result)
    if forecast_domain.check(c, spec, result["fit"], train):
        errors.append("between-sample domain")
    status = {
        "admission": entry,
        "violations": sorted(set(errors)),
        "warnings": decision.get("persistent", []),
        "information": result["information"],
    }
    if errors:
        return status, None
    signals = [protected.forecast.inputs(r) for r in train]
    model = {
        "id": "paired",
        "pin": pin,
        "status": "selected",
        "guarded": True,
        "spec": spec,
        "contract": c,
        "fit": result["fit"],
        "layout": {k: sorted(v) for k, v in signals[0].items() if k != "time"},
    }
    model["artifact_sha256"] = content_hash(model)
    if protected.forecast.predict(model, signals) != [
        r["predicted"] for r in result["curves"]
    ]:
        raise ValueError("Changed initial-only replay")
    return status, model


def _wins(arm: dict, base: float, control: dict) -> bool:
    """Both terminals must beat the reference and any settled focal-only control."""
    ceiling = base
    if control["agreement"]:
        ceiling = min(ceiling, control["attempts"][control["best"]]["score"])
    return arm["agreement"] and all(
        not r["collateral"] and r["score"] + paths.EPS < ceiling
        for r in arm["attempts"]
    )


def revise(root: Path, pin: str, e, refs: list, evidence: dict, before: dict) -> tuple:
    """Test the smallest edit first. Extend only for replicated collateral damage."""
    pick = evidence["nomination"]
    record = evidence["diagnostics"][pick["index"]]
    base = paths.loss(record["channels"], e.scales)
    out = {"base": base, "arms": {}, "selected": None}
    arms = out["arms"]
    selected = None
    ceiling = base
    for name in paths.POLICY["arms"]:
        current, extension = e, None
        if name == "shared_filter":
            joint = arms["joint"]
            if not joint["agreement"]:
                break
            affected = sorted(
                set.intersection(*(set(r["collateral"]) for r in joint["attempts"]))
            )
            update = paths.extend(e, evidence, affected)
            if not update:
                break
            spec, extension = update
            current = protected._engine(e.contract, spec, e.train, 100, e.substeps)
            if not current.free[current.keys.index(extension["key"])]:
                out["skipped"] = "unsupported filter gain"
                break
        proof = fit._diagnose(current.contract, current.spec, current.train)
        if proof["mean_excluded"]:
            out["skipped"] = "training error lower bound"
            break
        key = content_hash([pin, name, current.spec, extension])
        arms[name], rows = _test(
            root, key, current, refs, evidence, before, name, extension
        )
        if name == "focal" or not _wins(arms[name], base, arms["focal"]):
            continue
        # Spend a new coefficient only for a gain outside the optimizer's
        # agreement band. Both terminals must beat the simpler alternative.
        penalty = paths.POLICY["agreement_factor"] if extension else 1.0
        if max(r["score"] for r in rows) * penalty + paths.EPS >= ceiling:
            continue
        receipt, model = _accept(current, rows, proof, key)
        arms[name]["confirmation"] = receipt
        if model:
            out["selected"] = name
            selected = model
            ceiling = min(r["score"] for r in rows)
    return out, selected
