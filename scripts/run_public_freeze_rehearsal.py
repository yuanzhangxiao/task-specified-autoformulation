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
from autoformalism.research import public_freeze_policy as policy
from autoformalism.research import trajectory_shape_revision as shapes
from autoformalism.staged_topology import content_hash
from scripts.run_public_cstr_discovery import checkpoint

PUBLIC = Path("artifacts/phase-c-development-final-v2/public")
ROOT = Path("output/public-freeze-rehearsal-20261206")
CONFIG = Path("configs/public_freeze_rehearsal_v1.json")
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
        config["protocol"] != "public-construction-freeze-rehearsal-1"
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


def panel_issues(scored, name, limit):
    if scored["mean"] is None:
        return [f"{name}: incomplete forecasts"]
    issues = (
        [f"{name}: sampled domain or rollout failure"] if scored["hard_issues"] else []
    )
    if scored["mean"] > limit:
        issues.append(f"{name}: mean NMSE exceeds {limit:g}")
    return issues


def construct(root, plan, task, packet):
    """All decisions to generate equations use public training events only."""
    cfg = plan["settings"]
    contract = release.load_contract(packet)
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
            lambda inc=increments: generator.nominate(
                fitting,
                contract["units"],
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
        if not structure["graph_valid"]:
            return row | {"failure": "invalid inventory or closure"}
        screen = policy.equality_screen(
            desc, fitting, scales, cfg["data_witness_tolerance_in_fitting_sd"]
        )
        row["prefit"] = screen
        if screen["excluded"]:
            return row | {
                "failure": "equal upstream histories conflict with fitting observations"
            }
        signature = content_hash([upstream, candidate, "fit"])
        record = checkpoint(
            root,
            f"fits/{k}",
            signature,
            lambda: numeric_fit(candidate, fitting, cfg["max_nfev_per_fit"]),
        )
        if "failure" in record:
            return row | record
        model = record["model"]
        draws[k] = model
        fitted_desc = generator.describe(model)
        return row | {
            "description": fitted_desc,
            "structure": release.audit_structure(contract, fitted_desc),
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
    if parent and (target or required):
        target = target or required[1]

        def revise():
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
    for k in advance:
        final = checkpoint(
            root,
            f"refits/{k}",
            content_hash([upstream, k, draws[k]]),
            lambda k=k: numeric_fit(draws[k], all_training, cfg["max_nfev_per_fit"]),
        )
        if "failure" in final:
            final_status[k] = {"eligible": False, "reasons": [final["failure"]]}
            continue
        model = final_models[k] = final["model"]
        desc = generator.describe(model)
        stru = release.audit_structure(contract, desc)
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
        final_status[k] = {
            "eligible": not reasons,
            "reasons": reasons,
            "panel": after,
            "prefit": screen,
            "structure": stru,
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
            "fits_requested": nfits + len(advance),
            "refits_requested": len(advance),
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
    a = p.parse_args()
    if a.model or a.request:
        if not a.model or not a.request or a.train_only:
            p.error("Use --model and --request together for a frozen forecast")
        print(json.dumps(predict_frozen(a.model, json.loads(a.request.read_text()))))
        raise SystemExit
    with _lock(a.root):
        record = run(a.root, a.public, a.config, a.train_only)
    print(json.dumps(record, indent=2))
