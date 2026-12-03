"""One training-directed shape revision followed by frozen CSTR-easy forecasts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import trajectory_shape_revision as shapes
from autoformalism.staged_topology import content_hash
from scripts import bounded_rehearsal_cstr as parent
from scripts import cstr_shape_candidates as candidates
from scripts import run_bounded_rehearsal as rehearsal

DEFAULT = rehearsal.ROOT / "output/cstr-shape-revision-v1"
PARENT = "incumbent"
WIDTH = 2
NMSE_LIMIT = 0.10


def _public(split: str) -> dict:
    if split not in {"train", "val"}:
        raise ValueError("Require public training or development validation")
    rows = parent.thermal._read(parent.reactor.PUBLIC, parent.thermal.EASY, split)
    return {row.trajectory_id: row for row in rows}


def prepare(root: Path) -> dict:
    """Freeze the roster, fitting budgets and success criterion before screen fits."""
    old = parent.plan()
    ids = old["split"]["final_fit"]
    discovery, confirmation = ids[1::4], ids[3::4]
    fit = [i for i in ids if i not in discovery and i not in confirmation]
    if len(ids) != 16 or confirmation != old["selection_ids"]:
        raise ValueError("Unexpected training intervention roster")
    spec = parent.thermal._read(
        parent.reactor.PUBLIC, old["benchmark"], "specification"
    )
    inventory = candidates.inventory(spec)
    identity = rehearsal.execution_identity()
    for path in [Path(__file__), Path(candidates.__file__)]:
        identity[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return sealed_write(
        root / "plan.json",
        {
            "protocol": "public-whole-event-shape-revision-1",
            "implementation": identity,
            "benchmark": old["benchmark"],
            "public_hashes": {
                k: old[k]
                for k in ("prompt_sha256", "specification_sha256", "train_sha256")
            },
            "public_roles": old["public_roles"],
            "inventory": inventory,
            "policy_families": {
                "inherited": [
                    k for k, v in inventory.items() if v["law"] != candidates.STOCK
                ],
                "extended": list(inventory),
            },
            "parent_fit_budget": old["fit_budget"],
            "budget": {
                "screen": candidates.budget("screen"),
                "full": candidates.budget("full"),
                "equation_edits": WIDTH,
                "matched_parent_form_refit": 1,
                "rounds": 1,
            },
            "split": {
                "fit": fit,
                "discovery": discovery,
                "confirmation": confirmation,
                "refit": sorted(fit + discovery),
                "deployment": ids,
            },
            "features": shapes.SHAPE_POLICY,
            "parent": PARENT,
            "acceptance": {
                "maximum_mean_event_nmse": NMSE_LIMIT,
                "require_every_event": True,
                "require_every_applicable_feature": True,
            },
            "qualification_rule": (
                "Every event must have a physically admissible autonomous forecast "
                "passing "
                "all applicable shape checks. The mean event NMSE must be at most "
                "0.10. "
                "Require both the held-training confirmation and development "
                "validation panels."
            ),
            "allocation": (
                "Use an eight-event fit and four separate discovery forecasts. When an "
                "equation has a repeated failure, screen its registered families. "
                "Rank by "
                "passing the protection rule, fixes to the diagnosed feature, fewer "
                "lost "
                "features, joint passes and mean event NMSE. Advance up to two "
                "structural "
                "edits plus a coefficient-only comparison. Stop after one round."
            ),
            "deployment_rule": (
                "Confirm on four disjoint training events. Refit the selected family "
                "on all "
                "sixteen. Require it to preserve all of the refitted parent's training "
                "successes and fix the nominated feature twice. Otherwise deploy the "
                "parent."
            ),
            "scope": (
                "CSTR-easy has one observed receiving equation. The public balance "
                "roles, "
                "candidate grammar and numerical tolerances are supplied. Earlier "
                "development "
                "used these schedules. This rehearsal makes no final-test measurement."
            ),
        },
    )


def _fit(root, plan, family, stage, ids, rows) -> dict:
    path = root / "fits" / (content_hash([family, stage, ids]) + ".json")
    refs = {
        "plan": plan["artifact_sha256"],
        "family": family,
        "stage": stage,
        "ids": ids,
    }
    if path.exists():
        return rehearsal.linked(path, **refs)
    sample = [rows[k] for k in ids]
    try:
        if family == PARENT:
            result = parent._fit(
                sample, "concentration", 1.0, plan["parent_fit_budget"]
            )
        else:
            result = candidates.fit(sample, family, stage)
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        result = {"valid": False, "model": None, "reason": str(exc)}
    if family == PARENT and not result["valid"]:
        raise ValueError("Could not reproduce the parent on its fitting events")
    return sealed_write(path, {**refs, "result": result})


def _forecasts(models: dict, inputs: dict) -> dict:
    """Forecast solely from the allowed covariates and initial temperature."""
    curves, errors = {}, {}
    for family, model in models.items():
        try:
            if model is None:
                raise ValueError("No admissible fitted parameters")
            if family == PARENT:
                pred = parent.forecast(
                    model,
                    {
                        k: v
                        for k, v in inputs.items()
                        if k in ("time", "T0", "Tf", "Tj", "C")
                    },
                )
            else:
                pred = candidates.forecast(model, inputs)
            if set(pred) != {"T"} or not rehearsal._valid_series(inputs["time"], pred):
                raise ValueError("Incomplete temperature forecast")
            curves[family] = pred["T"]
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            errors[family] = str(exc)
    return {"time": inputs["time"], "predictions": curves, "errors": errors}


def _score(forecast: dict, observed: list, scale: float) -> dict:
    scores = {
        family: shapes.measure_shape(forecast["time"], observed, y, scale)
        for family, y in forecast["predictions"].items()
    }
    scores.update({k: {"error": v} for k, v in forecast["errors"].items()})
    return {
        "time": forecast["time"],
        "observed": observed,
        "predictions": forecast["predictions"],
        "scores": scores,
    }


def _panel(ids, rows, models) -> dict:
    scale = models[PARENT]["scale_K"]
    panel = {
        eid: _score(
            _forecasts(models, candidates.inputs(rows[eid])),
            list(rows[eid].targets["T"]),
            scale,
        )
        for eid in ids
    }
    if any("error" in row["scores"][PARENT] for row in panel.values()):
        raise ValueError("The incumbent did not forecast every training event")
    return panel


def _evidence(panel, key, target) -> dict:
    return {
        target: {
            e: r["scores"][key]
            for e, r in panel.items()
            if "error" not in r["scores"][key]
        }
    }


def _rank(panel, target, diagnosis, inventory) -> list[dict]:
    baseline = _evidence(panel, PARENT, target)
    results = []
    for key in inventory:
        child = _evidence(panel, key, target)
        try:
            evidence = shapes.compare_features(
                baseline, child, target, diagnosis["feature"]
            )
        except (ValueError, KeyError) as exc:
            results.append(
                {"id": key, "eligible": False, "failed": True, "reason": str(exc)}
            )
            continue
        rows = list(child[target].values())
        results.append(
            {
                "id": key,
                "eligible": evidence["eligible"],
                "failed": False,
                "restored": len(evidence["fixed_events"]),
                "lost": len(evidence["lost"]),
                "joint_passes": sum(x["joint_pass"] for x in rows),
                "mean_nmse": fmean(x["nmse"] for x in rows),
            }
        )
    return sorted(
        results,
        key=lambda r: (
            r["failed"],
            not r["eligible"],
            -r.get("restored", 0),
            r.get("lost", 0),
            -r.get("joint_passes", 0),
            r.get("mean_nmse", float("inf")),
            inventory[r["id"]]["complexity"],
            r["id"],
        ),
    )


def freeze(root: Path, plan: dict) -> dict:
    """Fit, diagnose, nominate and confirm using disjoint public training panels."""
    signature = plan["artifact_sha256"]
    path = root / "decision.json"
    if path.exists():
        return rehearsal.linked(path, plan=signature)
    rows = _public("train")
    split = plan["split"]
    (target,) = plan["public_roles"]["targets"]
    costs = []

    def models(keys, stage, ids):
        result = {}
        for key in keys:
            receipt = _fit(root, plan, key, stage, ids, rows)
            fit = receipt["result"]
            costs.append(
                {
                    "family": key,
                    "stage": stage,
                    "n_events": len(ids),
                    "valid": fit["valid"],
                    "receipt": receipt["artifact_sha256"],
                    "optimizer_stages": fit.get("optimizer_stages", []),
                }
            )
            result[key] = fit["model"] if fit["valid"] else None
        return result

    start = models([PARENT], "screen", split["fit"])
    discovery = _panel(split["discovery"], rows, start)
    diagnosis = shapes.diagnose(_evidence(discovery, PARENT, target))
    inventory = plan["inventory"]
    ranked = []
    if diagnosis["target"] is not None:
        if diagnosis["target"] != target:
            raise ValueError("No registered edit for diagnosed receiving equation")
        pool = models(inventory, "screen", split["fit"])
        discovery = _panel(split["discovery"], rows, start | pool)
        ranked = _rank(discovery, target, diagnosis, inventory)
    nominations = {}
    for name, allowed in plan["policy_families"].items():
        roster = [r for r in ranked if r["id"] in allowed]
        advanced = [
            r["id"] for r in roster if not r["failed"] and r["id"] != candidates.CONTROL
        ][:WIDTH]
        if any(r["id"] == candidates.CONTROL and not r["failed"] for r in roster):
            advanced.append(candidates.CONTROL)
        nominations[name] = {"advanced": advanced, "ranking": roster}
    sealed_write(
        root / "nomination.json",
        {"plan": signature, "diagnosis": diagnosis, "policies": nominations},
    )
    keys = sorted({k for n in nominations.values() for k in n["advanced"]})
    models12 = models([PARENT, *keys], "full", split["refit"])
    confirmation = _panel(split["confirmation"], rows, models12)
    decisions = {}
    for name, n in nominations.items():
        decisions[name] = shapes.select_revision(
            PARENT,
            {k: _evidence(confirmation, k, target) for k in [PARENT, *n["advanced"]]},
            diagnosis,
        )
    winners = sorted({d["selected"] for d in decisions.values()} | {PARENT})
    final = models(winners, "full", split["deployment"])
    audited = _panel(split["deployment"], rows, final)
    policies = {}
    for name, confirmation_decision in decisions.items():
        winner = confirmation_decision["selected"]
        deployed = winner
        refit_guard = {}
        if winner != PARENT:
            try:
                refit_guard = shapes.compare_features(
                    _evidence(audited, PARENT, target),
                    _evidence(audited, winner, target),
                    target,
                    diagnosis["feature"],
                )
            except (ValueError, KeyError) as exc:
                refit_guard = {"eligible": False, "reason": str(exc)}
            if not refit_guard["eligible"]:
                deployed = PARENT
        policies[name] = {
            "selected": deployed,
            "nomination": nominations[name],
            "confirmation": confirmation_decision,
            "deployment": {
                "confirmed": winner,
                "selected": deployed,
                "guard": refit_guard,
            },
        }
    retained = sorted({d["selected"] for d in policies.values()} | {PARENT})
    return sealed_write(
        path,
        {
            "plan": signature,
            "parent": PARENT,
            "diagnosis": diagnosis,
            **policies["extended"],
            "policies": policies,
            "models": {k: final[k] for k in retained},
            "inventory": {PARENT: inventory[candidates.CONTROL], **inventory},
            "internal": {"discovery": discovery, "confirmation": confirmation},
            "fit_receipts": costs,
        },
    )


def forecast(root: Path, plan: dict) -> dict:
    """Seal all model rollouts before giving the scorer access to outcomes."""
    decision = rehearsal.linked(root / "decision.json", plan=plan["artifact_sha256"])
    path = root / "forecasts.json"
    if path.exists():
        return rehearsal.linked(path, decision=decision["artifact_sha256"])
    rows = _public("val")
    forecasts = {
        eid: _forecasts(decision["models"], candidates.inputs(row))
        for eid, row in rows.items()
    }
    return sealed_write(
        path, {"decision": decision["artifact_sha256"], "events": forecasts}
    )


def qualify(panel: dict, key: str, limit: float) -> dict:
    """Count all scheduled events, including failures and applicable-only checks."""
    scores = [v["scores"][key] for v in panel.values()]
    ok = [v for v in scores if "error" not in v]
    mean = fmean(v["nmse"] for v in ok) if len(ok) == len(scores) and ok else None
    joint = sum(v["joint_pass"] for v in ok)
    return {
        "events": len(scores),
        "scored": len(ok),
        "joint_passes": joint,
        "mean_nmse": mean,
        "passed": mean is not None and mean <= limit and joint == len(scores),
    }


def assess(root: Path, plan: dict) -> dict:
    decision = rehearsal.linked(root / "decision.json", plan=plan["artifact_sha256"])
    predictions = rehearsal.linked(
        root / "forecasts.json", decision=decision["artifact_sha256"]
    )
    observations = parent.validation_observations()
    if set(observations) != set(predictions["events"]) or not observations:
        raise ValueError("Forecasted and observed event rosters differ")
    panel = {}
    for eid, obs in observations.items():
        pred = predictions["events"][eid]
        if (
            pred["time"] != obs["time"]
            or set(pred["predictions"]) | set(pred["errors"]) != set(decision["models"])
            or set(pred["predictions"]) & set(pred["errors"])
        ):
            raise ValueError("Forecast roster or time grid differs")
        panel[eid] = _score(
            pred, obs["targets"]["T"], decision["models"][PARENT]["scale_K"]
        )
    key = decision["selected"]
    limit = plan["acceptance"]["maximum_mean_event_nmse"]
    policies = {}
    for name, policy in decision["policies"].items():
        family = policy["selected"]
        conf = qualify(decision["internal"]["confirmation"], family, limit)
        val = qualify(panel, family, limit)
        policies[name] = {
            "selected": family,
            "confirmation": conf,
            "validation": val,
            "qualified": conf["passed"] and val["passed"],
        }
    return sealed_write(
        root / "summary.json",
        {
            "plan": plan["artifact_sha256"],
            "decision": decision["artifact_sha256"],
            "forecasts": predictions["artifact_sha256"],
            "selected": key,
            "parent": PARENT,
            "validation": panel,
            "test_data_opened": False,
            "policies": policies,
            "qualification": policies["extended"],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("plan", "freeze", "forecast", "assess", "run"),
        default="run",
        nargs="?",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    with _lock(args.output):
        plan = prepare(args.output)
        for key, action in (
            ("freeze", freeze),
            ("forecast", forecast),
            ("assess", assess),
        ):
            if args.stage in (key, "run"):
                result = action(args.output, plan)
                print(
                    json.dumps(
                        {
                            "stage": key,
                            "digest": result["artifact_sha256"],
                            "selected": result.get("selected"),
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
