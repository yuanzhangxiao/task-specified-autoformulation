"""Construct, revise and freeze forecasts under a predeclared public protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.rebuttal.staged_topology_campaign import runtime_source_hash
from autoformalism.research import freeze_candidates as generator
from autoformalism.research import freeze_contract as release
from autoformalism.research import pathway_equation_revision
from autoformalism.research import pathway_freeze_candidates as pathways
from autoformalism.research import public_freeze_policy as policy
from autoformalism.research import trajectory_shape_revision as shapes
from autoformalism.research.pathway_family_screen import family_screen
from autoformalism.research.pathway_public_contract import load_pathway_contract
from autoformalism.staged_topology import content_hash
from scripts.run_public_cstr_discovery import checkpoint

PUBLIC = Path("artifacts/phase-c-development-final-v2/public")
ROOT = Path("output/public-freeze-rehearsal-20261206")
CONFIG = Path("configs/public_freeze_rehearsal_v1.json")
PATHWAY = "pathway-construction-rehearsal-2"
NUMERIC_ERRORS = (ValueError, ArithmeticError, np.linalg.LinAlgError)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluator_identity() -> dict:
    """Require the numerical implementation used to export this model."""
    return {
        "model_code": digest(Path(generator.__file__)),
        "scalar_code": digest(Path(generator.scalar.__file__)),
        "packages": {k: version(k) for k in ("numpy", "scipy")},
    }


def plan_run(root: Path, public: Path, config: dict) -> dict:
    """Register only public specifications and training data identities."""
    if (
        config["protocol"] not in {"public-construction-freeze-rehearsal-1", PATHWAY}
        or config["provider_calls"] != 0
        or config["max_revision_rounds"] != 1
    ):
        raise ValueError("Unsupported protocol or budget")
    return sealed_write(
        root / "plan.json",
        {
            "settings": config,
            "source": runtime_source_hash(),
            "public_domains": digest(
                Path(__file__).with_name("public_target_bounds.py")
            ),
            "runner": digest(Path(__file__)),
            "checkpoint_helper": digest(
                Path(__file__).with_name("run_public_cstr_discovery.py")
            ),
            "packages": {k: version(k) for k in ("numpy", "scipy", "pydantic")},
            **(
                {
                    "reviewed_contracts": {
                        label: content_hash(
                            load_pathway_contract(
                                public / packet, config["reviewed_profiles"][label]
                            )
                        )
                        for label, packet in config["tasks"].items()
                    }
                }
                if config["protocol"] == PATHWAY
                else {}
            ),
            "public_training": {
                label: {
                    name: digest(public / packet / name)
                    for name in (
                        "proposer_prompt.txt",
                        "specification.json",
                        "train.json",
                    )
                }
                for label, packet in config["tasks"].items()
            },
        },
    )


def forecasts(model, rows, contract):
    curves, errors = {}, {}
    for row in rows:
        try:
            prediction = generator.forecast(
                model, **release.forecast_inputs(row, contract)
            )
            curves[row["id"]] = {k: v.tolist() for k, v in prediction.items()}
        except NUMERIC_ERRORS as exc:
            errors[row["id"]] = f"{type(exc).__name__}: {exc}"
    return curves, errors


def panel(model, rows, contract, scales, settings):
    curves, errors = forecasts(model, rows, contract)
    scored = policy.score_panel(
        curves,
        rows,
        scales,
        contract["target_domains"],
        settings["sampled_domain_tolerance"],
    )
    return scored | {"numerical_errors": errors}


def numeric_fit(candidate, rows, nfev):
    try:
        return {"model": generator.fit_candidate(candidate, rows, max_nfev=nfev)}
    except NUMERIC_ERRORS as exc:
        return {"failure": f"{type(exc).__name__}: {exc}"}


def pathway_structure(candidate, contract):
    """Check public obligations and the declared route on the actual equations."""
    record = release.audit_structure(contract, generator.describe(candidate))
    reserved = pathways.audit_routes(contract, candidate)
    return record | {
        "valid": record["valid"] and reserved["valid"],
        "violations": record["violations"] + reserved["violations"],
        "assigned_routes": reserved,
    }


def screened_fit(candidate, rows, contract, scales, cfg, fit):
    """Screen every base, revision and refit before invoking its fit callback."""
    # Every coefficient is free to move in a refit, including exact zeros.
    free = candidate | {
        "terms": {
            y: [generator._item(generator._term(term)) for term in terms]
            for y, terms in candidate["terms"].items()
        }
    }
    structure = pathway_structure(free, contract)
    result = {"structure": structure, "fit_requested": False}
    if not structure["valid"]:
        return result | {
            "prefit": {
                "status": "invalid_structure",
                "excluded": True,
                "witnesses": [],
            },
            "failure": "; ".join(structure["violations"]),
        }
    tol = cfg["data_witness_tolerance_in_fitting_sd"]
    histories = policy.equality_screen(generator.describe(free), rows, scales, tol)
    family = family_screen(free, rows, scales, tol)
    witnesses = histories["witnesses"] + family["witnesses"]
    screen = {
        "status": "conflict" if witnesses else "no_established_conflict",
        "excluded": bool(witnesses),
        "witnesses": witnesses,
        "history": histories,
        "family": family,
    }
    if witnesses:
        return result | {
            "prefit": screen,
            "failure": "certified training contradiction at pointwise tolerance",
        }
    return result | {"prefit": screen, "fit_requested": True, **fit()}


def panel_evidence(panel, targets):
    """Organize whole-event features for the protected-revision rule."""
    return {
        t: {k: r["targets"][t] for k, r in panel["events"].items()} for t in targets
    }


def protected_comparison(parent_panel, child_panel, targets, diagnosis):
    """A partial forecast cannot establish that a previous shape was preserved."""
    if parent_panel["mean"] is None or child_panel["mean"] is None:
        return {"eligible": False, "reason": "incomplete confirmation forecast"}
    try:
        return shapes.compare_features(
            panel_evidence(parent_panel, targets),
            panel_evidence(child_panel, targets),
            diagnosis["target"],
            diagnosis["feature"],
        )
    except ValueError as exc:
        return {"eligible": False, "reason": str(exc)}


def panel_issues(scored, name, limit):
    if scored["mean"] is None:
        return [f"{name}: incomplete forecasts"]
    issues = (
        [f"{name}: sampled domain or rollout failure"] if scored["hard_issues"] else []
    )
    if scored["mean"] > limit:
        issues.append(f"{name}: mean NMSE exceeds {limit:g}")
    return issues


def construct(root, plan, task, packet, *, first_fits_only=False):
    """All decisions to generate equations use public training events only."""
    cfg = plan["settings"]
    integrated = cfg["protocol"] == PATHWAY
    contract = (
        load_pathway_contract(packet, cfg["reviewed_profiles"][task])
        if integrated
        else release.load_contract(packet)
    )
    if contract["benchmark_id"] != cfg["tasks"][task]:
        raise ValueError("Public identifier mismatch")
    data = release.load_events(packet, "train", contract)
    ids = sorted(data)
    split = {"fit": ids[::2], "diagnosis": ids[1::4], "confirmation": ids[3::4]}
    if min(map(len, split.values())) < 2:
        raise ValueError("Too few whole events for the registered partitions")
    fitting, probe, confirm = ([data[k] for k in v] for v in split.values())
    all_training = [data[k] for k in ids]
    scales = policy.fitting_scales(fitting, contract["targets"])
    upstream = content_hash([plan["artifact_sha256"], task, contract, split])
    constructed = {}
    origins = {}
    for increments in (False, True):
        roster = checkpoint(
            root,
            f"bases-{int(increments)}",
            upstream,
            lambda inc=increments: (
                pathways.nominate if integrated else generator.nominate
            )(
                fitting,
                contract if integrated else contract["units"],
                max_terms=cfg["max_base_terms_per_target"],
                finalists=cfg["base_finalists_per_vocabulary"],
                allow_increments=inc,
            ),
        )
        for candidate in roster:
            k = candidate["id"]
            constructed[k] = candidate
            origins.setdefault(k, []).append(
                "levels_and_changes" if increments else "levels"
            )
    rows, draws = {}, {}

    def train_one(candidate, stage):
        k = candidate["id"]
        desc = generator.describe(candidate)
        structure = release.audit_structure(contract, desc)
        row = {
            "stage": stage,
            "origin": origins.get(k, ["memory"]),
            "description": desc,
            "structure": structure,
        }

        def request():
            return checkpoint(
                root,
                f"fits/{k}",
                content_hash([upstream, candidate, "fit"]),
                lambda: numeric_fit(candidate, fitting, cfg["max_nfev_per_fit"]),
            )

        if integrated:
            record = screened_fit(candidate, fitting, contract, scales, cfg, request)
            row.update(
                {
                    field: record[field]
                    for field in ("structure", "prefit", "fit_requested")
                }
            )
        else:
            if not structure["graph_valid"]:
                return row | {"failure": "invalid inventory or closure"}
            screen = policy.equality_screen(
                desc, fitting, scales, cfg["data_witness_tolerance_in_fitting_sd"]
            )
            row["prefit"] = screen
            if screen["excluded"]:
                return row | {
                    "failure": (
                        "equal upstream histories conflict with fitting observations"
                    )
                }
            record = request()
        if "failure" in record:
            return row | record
        model = record["model"]
        if integrated:
            fitted_structure = pathway_structure(model, contract)
            if not fitted_structure["valid"]:
                return row | {
                    "structure": fitted_structure,
                    "failure": "fitting erased a required route",
                }
        draws[k] = model
        fitted_desc = generator.describe(model)
        return row | {
            "description": fitted_desc,
            "structure": fitted_structure
            if integrated
            else release.audit_structure(contract, fitted_desc),
            "fit": panel(model, fitting, contract, scales, cfg),
            "optimizer_nfev": model["optimizer_nfev"],
        }

    for key, candidate in constructed.items():
        rows[key] = train_one(candidate, "base")
    available = [k for k in draws if rows[k]["fit"]["mean"] is not None]
    parent = None
    diagnosis = {"status": "no_base_candidate"}
    if available:
        parent = min(
            available,
            key=lambda k: (
                bool(rows[k]["fit"]["hard_issues"]),
                not rows[k]["structure"]["valid"],
                rows[k]["fit"]["mean"],
                k,
            ),
        )
        base = draws[parent]
        evidence = panel(base, probe, contract, scales, cfg)
        diagnosis = {"status": "incomplete_diagnosis_forecast"}
        if evidence["mean"] is not None:
            diagnosis = shapes.diagnose(
                {
                    t: {k: r["targets"][t] for k, r in evidence["events"].items()}
                    for t in contract["targets"]
                }
            )
        diagnosis["parent_diagnosis_panel"] = evidence
    elif constructed:
        parent = min(constructed, key=lambda k: (constructed[k]["interval_score"], k))
        base = constructed[parent]
        witness = rows[parent].get("prefit", {}).get("witnesses", [])
        diagnosis = {
            "status": "prefit_repair" if witness else "no_fitted_parent",
            "target": witness[0]["target"] if witness else None,
        }
    required = next(
        (
            (r["source"], r["target"])
            for r in contract["required_paths"]
            if r["kind"] == "delayed_path"
        ),
        None,
    )
    target = diagnosis.get("target")
    if parent and (target or (required and not integrated)):
        target = target or required[1]

        def revise():
            if integrated:
                # A scalar under constant forcing cannot turn back. In that case a
                # nonlinear static input term alone still cannot fix the witness.
                prefit = rows[parent].get("prefit", {})
                holds = any(
                    w.get("kind") == "scalar_hold_turns" and w["target"] == target
                    for w in prefit.get("witnesses", [])
                )
                if holds and not base["memory"]:
                    delayed = generator.nominate_memory(
                        base,
                        fitting,
                        contract["units"],
                        target=target,
                        finalists=1,
                    )
                    if not delayed:
                        return []
                    root_model = delayed[0] | {
                        "pathway_routes": base.get("pathway_routes", [])
                    }
                else:
                    root_model = base
                return pathway_equation_revision.nominate(
                    root_model,
                    fitting,
                    target,
                    finalists=cfg["max_revisions"],
                )
            return generator.nominate_memory(
                base,
                fitting,
                contract["units"],
                target=target,
                required_link=required,
                max_terms=cfg["max_base_terms_per_target"],
                finalists=cfg["max_revisions"],
            )

        revision_stage = checkpoint(
            root,
            "revision-roster",
            content_hash([upstream, parent, diagnosis, required]),
            revise,
        )
        for candidate in revision_stage:
            key = candidate["id"]
            if key in constructed:
                continue
            constructed[key] = candidate
            rows[key] = train_one(candidate, "revision") | {"parent": parent}

    if first_fits_only:
        # The direction controller owns the next decision and its confirmation.
        return sealed_write(
            root / "first-fits.json",
            {
                "plan": plan["artifact_sha256"],
                "task": task,
                "split": split,
                "supports": sorted(constructed),
                "fitted": sorted(draws),
            },
        )

    for k, r in rows.items():
        if k in draws:
            r["confirmation"] = panel(draws[k], confirm, contract, scales, cfg)
            reasons = list(r["structure"]["violations"])
            for category in ("fit", "confirmation"):
                reasons.extend(
                    panel_issues(r[category], category, cfg["max_mean_nmse"])
                )
        else:
            reasons = [r["failure"]]
        r["admission"] = {"eligible": not reasons, "reasons": reasons}
    if integrated and diagnosis["status"] == "revise":
        for r in rows.values():
            if (
                r["stage"] != "revision"
                or r.get("confirmation", {}).get("mean") is None
            ):
                continue
            check = protected_comparison(
                rows[parent]["confirmation"],
                r["confirmation"],
                contract["targets"],
                diagnosis,
            )
            r["protected_revision"] = check
            if not check["eligible"]:
                r["admission"]["eligible"] = False
                r["admission"]["reasons"].append(
                    "confirmation failed the protected shape repair"
                )
    candidates = [k for k, r in rows.items() if r["admission"]["eligible"]]
    completed = [k for k in draws if rows[k]["confirmation"]["mean"] is not None]
    diagnostic = (
        min(completed, key=lambda k: (rows[k]["confirmation"]["mean"], k))
        if completed
        else None
    )
    advance = sorted(set(candidates) | ({diagnostic} if diagnostic else set()))
    nfits = sum("prefit" in r and not r["prefit"]["excluded"] for r in rows.values())
    if nfits + len(advance) > cfg["max_fits_per_task"]:
        raise ValueError("Planned fits exceed the registered budget")
    final_models, final_status = {}, {}
    refit_calls = 0
    for k in advance:

        def refit(k=k):
            return checkpoint(
                root,
                f"refits/{k}",
                content_hash([upstream, k, draws[k]]),
                lambda: numeric_fit(draws[k], all_training, cfg["max_nfev_per_fit"]),
            )

        final = (
            screened_fit(draws[k], all_training, contract, scales, cfg, refit)
            if integrated
            else refit()
        )
        refit_calls += int(final.get("fit_requested", True))
        if "failure" in final:
            final_status[k] = {
                "eligible": False,
                "reasons": [final["failure"]],
                **({"prefit": final["prefit"]} if integrated else {}),
            }
            continue
        model = final_models[k] = final["model"]
        desc = generator.describe(model)
        stru = (
            pathway_structure(model, contract)
            if integrated
            else release.audit_structure(contract, desc)
        )
        if integrated and not stru["valid"]:
            del final_models[k]
            final_status[k] = {
                "eligible": False,
                "reasons": stru["violations"],
                "structure": stru,
            }
            continue
        after = panel(model, all_training, contract, scales, cfg)
        screen = policy.equality_screen(
            desc, all_training, scales, cfg["data_witness_tolerance_in_fitting_sd"]
        )
        reasons = (
            rows[k]["admission"]["reasons"]
            + stru["violations"]
            + panel_issues(after, "all_training", cfg["max_mean_nmse"])
        )
        if screen["excluded"]:
            reasons.append("equal histories conflict after refit")
        refit_review = {}
        if integrated:
            refit_review = {"prefit": final["prefit"], "fitted_history_check": screen}
            if k in candidates and rows[k].get("protected_revision"):
                # The original confirmation panel is now in the refit. This is
                # a preservation check, not another independent test.
                comparison = protected_comparison(
                    rows[parent]["confirmation"],
                    panel(model, confirm, contract, scales, cfg),
                    contract["targets"],
                    diagnosis,
                )
                refit_review["protected_after_refit"] = comparison
                if not comparison["eligible"]:
                    reasons.append("refit lost the confirmed shape repair")
        final_status[k] = {
            "eligible": not reasons,
            "reasons": reasons,
            "panel": after,
            "prefit": screen,
            "structure": stru,
            **refit_review,
        }
    return sealed_write(
        root / "training.json",
        {
            "plan": plan["artifact_sha256"],
            "task": task,
            "contract": contract,
            "split": split,
            "scales": scales,
            "parent": parent,
            "diagnosis": diagnosis,
            "rows": rows,
            "models": final_models,
            "refits": final_status,
            "diagnostic": diagnostic if diagnostic in final_models else None,
            "shortlist": [k for k in advance if final_status[k]["eligible"]],
            "fits_requested": nfits + refit_calls,
            "refits_requested": refit_calls,
        },
    )


def evaluate(root: Path, training: dict, packet: Path, settings: dict):
    """Predict with the locked roster; official validation may only select an ID."""
    contract = training["contract"]
    models = training["models"]
    data = release.load_events(packet, "val", contract)
    rows = [data[k] for k in sorted(data)]
    predictions, errors = {}, {}
    for k, model in models.items():
        predictions[k], errors[k] = forecasts(model, rows, contract)
    sealed_write(
        root / "validation-forecasts.json",
        {
            "training": training["artifact_sha256"],
            "validation_input_sha256": content_hash(
                [release.forecast_inputs(r, contract) for r in rows]
            ),
            "forecasts": predictions,
            "errors": errors,
        },
    )
    scores = {
        k: policy.score_panel(
            p,
            rows,
            training["scales"],
            contract["target_domains"],
            settings["sampled_domain_tolerance"],
        )
        for k, p in predictions.items()
    }
    desc = {k: generator.describe(m) for k, m in models.items()}
    primary = policy.decide_primary(
        scores,
        desc,
        training["shortlist"],
        settings["max_mean_nmse"],
        settings["practical_nmse_margin"],
    )
    curves = {
        e: {
            "time": r["time"],
            "observed": r["targets"],
            "predictions": {k: p[e] for k, p in predictions.items() if e in p},
        }
        for e, r in sorted(data.items())
    }
    decisions = {
        k: {
            "training": training["refits"][k]["reasons"],
            "validation": panel_issues(
                scores[k], "validation", settings["max_mean_nmse"]
            ),
            "mechanism": training["refits"][k]["structure"]["mechanism_status"],
        }
        for k in models
    }
    result = sealed_write(
        root / "development.json",
        {
            "training": training["artifact_sha256"],
            "validation_sha256": digest(packet / "val.json"),
            "primary": primary,
            "diagnostic": training["diagnostic"],
            "shortlist": training["shortlist"],
            "scores": scores,
            "descriptions": desc,
            "curves": curves,
            "decisions": decisions,
        },
    )
    sealed_write(
        root / "forecast-model.json",
        {
            "plan": training["plan"],
            "development": result["artifact_sha256"],
            "evaluator": evaluator_identity(),
            "primary": primary,
            "status": "forecast_only" if primary else "abstained",
            "model": models.get(primary),
            "description": desc.get(primary),
            "contract": contract,
            "scales": training["scales"],
            "validation_was_used_for_selection": True,
        },
    )
    return result


def run(root: Path, public: Path, config: Path, train_only=False):
    cfg = json.loads(config.read_text())
    plan = plan_run(root, public, cfg)
    training = {
        k: construct(root / k, plan, k, public / v) for k, v in cfg["tasks"].items()
    }
    roster = sealed_write(
        root / "rosters.json",
        {
            "plan": plan["artifact_sha256"],
            "tasks": {k: r["artifact_sha256"] for k, r in training.items()},
        },
    )
    if train_only:
        return roster
    decisions = {
        k: evaluate(root / k, r, public / cfg["tasks"][k], cfg)
        for k, r in training.items()
    }
    return sealed_write(
        root / "summary.json",
        {
            "rosters": roster["artifact_sha256"],
            "test_data_opened": False,
            "llm_calls": 0,
            "tasks": {
                k: {
                    "development": d["artifact_sha256"],
                    "primary": d["primary"],
                    "diagnostic": d["diagnostic"],
                    "fits_requested": training[k]["fits_requested"],
                }
                for k, d in decisions.items()
            },
        },
    )


def predict_frozen(bundle: Path, request: dict) -> dict:
    """Forecast from a verified primary export and forecast-time observations only."""
    frozen = sealed_read(bundle)
    if frozen["evaluator"] != evaluator_identity():
        raise ValueError("Frozen evaluator identity differs")
    if not frozen["primary"] or frozen["model"] is None:
        raise ValueError("This task abstained; no primary is available")
    if set(request) != {"time", "initial", "supplied"}:
        raise ValueError(
            "Expected only time, initial target observations and supplied inputs"
        )
    prediction = generator.forecast(frozen["model"], **request)
    return {k: curve.tolist() for k, curve in prediction.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--public", type=Path, default=PUBLIC)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--model", type=Path, help="Forecast from an exported primary")
    p.add_argument(
        "--request", type=Path, help="JSON object with time, initial and supplied"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--direction-repair",
        action="store_true",
        help="Run staged construction through directional training repair",
    )
    mode.add_argument(
        "--direction-repair-from",
        type=Path,
        help="Continue an existing staged run using original training fits",
    )
    p.add_argument("--task", help="Task in the staged construction configuration")
    a = p.parse_args()
    if a.direction_repair or a.direction_repair_from or a.task:
        if (
            not (a.direction_repair or a.direction_repair_from)
            or not a.task
            or a.model
            or a.request
            or a.root == ROOT
        ):
            p.error(
                "Directional repair requires its mode, --task, and a separate --root"
            )
        origin = a.direction_repair_from or a.root / "construction"
        if a.root.resolve() == origin.resolve():
            p.error("Use a separate results directory for the directional continuation")
        from scripts.run_fitted_direction_repair import run as continue_training

        with _lock(a.root):
            if a.direction_repair:
                cfg = json.loads(a.config.read_text())
                if cfg["protocol"] != PATHWAY or a.task not in cfg["tasks"]:
                    p.error(
                        "Use a staged pathway --config containing the requested task"
                    )
                plan = plan_run(origin, a.public, cfg)
                construct(
                    origin / a.task,
                    plan,
                    a.task,
                    a.public / cfg["tasks"][a.task],
                    first_fits_only=True,
                )
            out = continue_training(a.root, a.public, origin, a.task)
        print(
            json.dumps(
                {
                    k: out[k]
                    for k in (
                        "task",
                        "anchor_id",
                        "selected",
                        "accepted",
                        "decision_reasons",
                    )
                },
                indent=2,
            )
        )
        raise SystemExit
    if a.model or a.request:
        if not a.model or not a.request or a.train_only:
            p.error("Use --model and --request together for a frozen forecast")
        print(json.dumps(predict_frozen(a.model, json.loads(a.request.read_text()))))
        raise SystemExit
    with _lock(a.root):
        record = run(a.root, a.public, a.config, a.train_only)
    print(json.dumps(record, indent=2))
