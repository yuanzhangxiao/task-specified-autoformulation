"""Run a fitting-event-triggered comparison of the basal and suppression equations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import audit_t2_basal_effect as audit
from scripts import export_t2_meal_revision_candidate as equation_export
from scripts import run_t2_basal_equilibrium as basal
from scripts import t2_basal_equilibrium_fits as basal_fits

DEFAULT = basal.prior.ROOT / "output/t2-insulin-undershoot-20261130"
CONFIG = basal.prior.ROOT / "configs/t2_insulin_undershoot_v1.json"


def prepare(root: Path, config: dict, rows: dict, engine) -> dict:
    """Freeze the two families, holdout roles, training data and inherited code."""
    groups = basal.prior._groups(config)
    if set(rows) != {k for ids in groups.values() for k in ids} or any(
        row["trajectory_id"] != key for key, row in rows.items()
    ):
        raise ValueError("Require exactly the registered public training events")
    sources = (
        __file__,
        engine.__file__,
        basal.__file__,
        basal_fits.__file__,
        audit.__file__,
        basal.original.__file__,
        basal.meal.__file__,
        basal.prior.__file__,
        equation_export.__file__,
    )
    return sealed_write(
        root / "plan.json",
        {
            "config": config,
            "training_sha256": content_sha256(rows),
            "config_sha256": content_sha256(config),
            "code": {p.name: basal.prior._hash(p) for p in map(Path, sources)},
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


def diagnose(rows: list[dict], tolerance: float) -> dict:
    """Prove the largest unavoidable error for the parent on each fitting event."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Require a finite nonnegative trigger tolerance")
    calibration = basal_fits.fasting_calibration(rows)
    witnesses = {
        r["trajectory_id"]: audit.floor_witness(
            r["time"], r["targets"]["I"], calibration["basal_level"]
        )
        for r in rows
    }
    affected = [k for k, w in witnesses.items() if w["error_lower_bound"] > tolerance]
    return {
        "fit_ids": [r["trajectory_id"] for r in rows],
        "basal_calibration": calibration,
        "error_bound": "max(0, min(I(0), B) - min_t observed I(t))",
        "tolerance_pmol_L": tolerance,
        "witnesses": witnesses,
        "affected": affected,
        "affected_count": len(affected),
        "triggered": bool(affected),
    }


def _panel(root: Path, name: str, ids: list, plan: dict, rows: dict, engine):
    config = plan["config"]
    trigger = sealed_write(
        root / "triggers" / f"{name}.json",
        {
            "plan_sha256": plan["artifact_sha256"],
            "panel": name,
            **diagnose([rows[k] for k in ids], config["trigger_tolerance_pmol_L"]),
        },
    )
    enrolled = (
        config["arms"] if trigger["triggered"] else {"parent": config["arms"]["parent"]}
    )
    panel, endpoints = basal._fits(
        root, name, ids, plan, config | {"arms": enrolled}, rows, engine
    )
    endpoints.setdefault("revised", {})
    return panel, endpoints, trigger


def select(root: Path, config: dict, rows: dict, engine) -> dict:
    """Choose each start on four events after that panel's fit-only trigger."""
    plan = prepare(root, config, rows, engine)
    groups = basal.prior._groups(config)
    panels, triggers, episodes = {}, {}, []
    for a, b, c, d in config["folds"]:
        ids, name = groups[a] + groups[b], a + b
        panel, endpoints, trigger = _panel(root, name, ids, plan, rows, engine)
        panels[name], triggers[name] = (
            panel["artifact_sha256"],
            trigger["artifact_sha256"],
        )
        for s, h in ((c, d), (d, c)):
            episodes.append(
                {
                    "episode": name + "-" + s,
                    "panel": name,
                    "fit_ids": ids,
                    "selection_ids": groups[s],
                    "assessment_ids": groups[h],
                    "arms": basal._choices(
                        endpoints, [rows[k] for k in groups[s]], panel["scales"], engine
                    ),
                }
            )
    return sealed_write(
        root / "choices.json",
        {
            "plan_sha256": plan["artifact_sha256"],
            "panels": panels,
            "triggers": triggers,
            "episodes": episodes,
        },
    )


def _choices_for(root: Path, plan: dict) -> dict:
    choices = sealed_read(root / "choices.json")
    if choices["plan_sha256"] != plan["artifact_sha256"]:
        raise ValueError("Start selection used a different plan")
    return choices


def assess(root: Path, config: dict, rows: dict, engine) -> dict:
    """Score each selected model on its four separate assessment events."""
    plan = prepare(root, config, rows, engine)
    choices = _choices_for(root, plan)
    arms = {
        arm: {"events": {}, "failures": {}, "choices": {}, "fit_requests": 0, "nfev": 0}
        for arm in config["arms"]
    }
    for name, digest in choices["panels"].items():
        panel = sealed_read(root / "panels" / f"{name}.json")
        trigger = sealed_read(root / "triggers" / f"{name}.json")
        if (
            panel["artifact_sha256"] != digest
            or trigger["artifact_sha256"] != choices["triggers"][name]
        ):
            raise ValueError("Panel or trigger changed after selection")
        for arm, dest in arms.items():
            keys = panel["requests"].get(arm, [])
            dest["fit_requests"] += len(keys)
            dest["nfev"] += sum(panel["nfev"][k] for k in keys)
            for ep in (e for e in choices["episodes"] if e["panel"] == name):
                key, ids = ep["arms"][arm]["fit"], ep["assessment_ids"]
                dest["choices"][ep["episode"]] = key
                if key is None:
                    reason = "no fitting witness" if not keys else "no qualified start"
                    dest["failures"].update(dict.fromkeys(ids, reason))
                    continue
                receipt = sealed_read(root / "fits" / name / f"{key}.json")
                if receipt["artifact_sha256"] != panel["fit_digests"][key]:
                    raise ValueError("Endpoint changed after selection")
                scored, curves = basal._score(
                    receipt["endpoint"],
                    [rows[i] for i in ids],
                    panel["scales"],
                    engine,
                    curves=True,
                )
                sealed_write(
                    root / "curves" / ep["episode"] / f"{arm}.json",
                    {
                        "choices_sha256": choices["artifact_sha256"],
                        "fit": key,
                        "events": curves,
                        "failures": scored["failures"],
                    },
                )
                dest["events"].update(scored["events"])
                dest["failures"].update(scored["failures"])
    for dest in arms.values():
        if set(dest["events"]) | set(dest["failures"]) != set(rows):
            raise ValueError("Incomplete assessment")
        dest.update(
            assessment_attempted=len(rows),
            assessment_qualified=len(dest["events"]),
            metrics=basal.summarize_events(dest["events"]) if dest["events"] else {},
        )
    return sealed_write(
        root / "summary.json",
        {
            "choices_sha256": choices["artifact_sha256"],
            "arms": arms,
        },
    )


def export(root: Path, config: dict, rows: dict, engine) -> dict:
    """Refit under the same budgets and freeze both models before validation."""
    plan = prepare(root, config, rows, engine)
    choices = _choices_for(root, plan)
    ids = sorted(rows)
    panel, endpoints, trigger = _panel(root, "ALL", ids, plan, rows, engine)
    selections = basal._choices(
        endpoints, [rows[k] for k in ids], panel["scales"], engine
    )
    models, skipped = {}, {}
    for arm, result in selections.items():
        key = result["fit"]
        if key is None:
            skipped[arm] = (
                "no fitting witness" if not endpoints[arm] else "no qualified start"
            )
            continue
        endpoint = endpoints[arm][key]
        constructor = Path(engine.__file__).name
        model = sealed_write(
            root / "deployment" / arm / "model.json",
            {
                "plan_sha256": plan["artifact_sha256"],
                "panel_sha256": panel["artifact_sha256"],
                "trigger_sha256": trigger["artifact_sha256"],
                "fit_sha256": panel["fit_digests"][key],
                "fit": key,
                "endpoint": endpoint,
                "equations": engine.equations(endpoint["family"]),
                "training_selection": result,
                "training_metrics": result["candidates"][key]["metrics"],
                "constructor": f"scripts/{constructor}",
                "constructor_sha256": plan["code"][constructor],
            },
        )
        models[arm] = model["artifact_sha256"]
    return sealed_write(
        root / "deployment/manifest.json",
        {
            "models": models,
            "skipped": skipped,
            "fit_ids": ids,
            "plan_sha256": plan["artifact_sha256"],
            "choices_sha256": choices["artifact_sha256"],
            "trigger_sha256": trigger["artifact_sha256"],
            "selection": "best five-component training score per enrolled family",
            "test_accessed": False,
            "official_validation_accessed": False,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {"plan": prepare, "select": select, "assess": assess, "export": export}
    parser.add_argument("stage", nargs="?", default="run", choices=(*stages, "run"))
    parser.add_argument("--root", type=Path, default=DEFAULT)
    args = parser.parse_args()
    from scripts import t2_insulin_undershoot_fits as engine

    cfg, rows = json.loads(CONFIG.read_text()), basal.original.load_rows()
    with _lock(args.root):
        for stage in (
            ("select", "export", "assess") if args.stage == "run" else (args.stage,)
        ):
            result = stages[stage](args.root, cfg, rows, engine)
    print(
        json.dumps({"stage": args.stage, "artifact_sha256": result["artifact_sha256"]})
    )


if __name__ == "__main__":
    main()
