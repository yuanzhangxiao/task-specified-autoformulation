"""Reconstruct fitted models, compare integrators, then measure all sealed forecasts."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import audit as previous
from scripts.coupled_revision import equations, records, replay, review
from scripts.forecast_all import score
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.shape_screen import diagnose

from . import deliver, policy, predict, run, shapes


def identity():
    return {
        "audit": content_hash(Path(__file__).read_text()),
        "numerics": records.sources("audit", "replay", "equations", "records"),
        "scoring": content_hash(Path(score.__file__).read_text()),
        "comparison": content_hash(Path(diagnose.__file__).read_text()),
    }


def _equations(law, setting, requests):
    """Attach every actual internal initial condition and the public time conversion."""
    values = equations.describe(law, setting["model"])
    initial = []
    for q, r in zip(law.schedules, requests, strict=True):
        scale = q.dt / np.diff(r["time"])
        initial.append(
            {
                "state": q.start.tolist(),
                "supplied": q.signals[0].tolist(),
                "ds_dt": float(scale[0])
                if np.allclose(scale, scale[0], rtol=1e-10, atol=1e-12)
                else scale.tolist(),
            }
        )
    route = setting["route"]
    if route:
        values["input_binding"] = {
            "coordinate": values["signals"][-1],
            "name": route["driver"],
            "origin": route.get("origin", 0.0),
            "divisor": route["scale"],
        }
    return values | {"initial": initial}


def _check(study, proof, requests, choice, setting, grid):
    """Use separate implementations of the RK stages and nonlinear edits."""
    m = setting["model"]
    team, graph = predict.bind(study.record, setting, proof, requests)
    a = replace(study, team=team)
    checked = a.review(m, grid)
    if checked["problems"]:
        raise ArithmeticError("Selected model failed reconstruction")
    report = checked["report"]
    records.same(
        report, choice["review"]["report"], "Changed prediction or diagnostics"
    )
    alt = replay.alternative(team.law, m, setting["parts"])
    regular, gap = predict.simulate(study.record, team, setting, requests, study.scales)
    arrays = diagnose.arrays(regular, team.law.targets)
    delta = diagnose.gap(alt, arrays, study.sd)
    if (
        not np.isfinite(delta)
        or delta > 1e-5
        or study.scores(regular)["nmse"] != report["nmse"]
    ):
        raise ArithmeticError("Independent replay differs from selected forecast")
    return {
        "curves": regular,
        "graph": graph,
        "equations": _equations(team.law, setting, requests),
        "metrics": {
            "nmse": report["nmse"],
            "agreement_sd": delta,
            "grid_gap_sd": gap,
            "alternate_nmse": diagnose._mse(alt, study.observations, study.sd),
        },
    }


def check_all(study, proof, value, requests, issued):
    """The same rule applies to a parent, an equation edit and a new path."""
    cache, stats, curves = {}, {}, {}
    anchor = value["stages"]["parent"]["review"]["report"]
    ordered = {}
    for name in run.STAGES:
        choice = value["stages"][name]
        setting = predict.rule(value, name)
        key = content_hash(setting)
        if key not in cache:
            cache[key] = _check(study, proof, requests, choice, setting, value["grid"])
        item = cache[key]
        after = choice["review"]["report"]
        if review.lost(anchor, after) or shapes.lost(anchor, after):
            raise ValueError("Lost a prior success")
        if name == "final":
            records.same(item["graph"], value["final_graph"], "Changed final graph")
        stats[name] = item["metrics"] | {
            "id": choice["id"],
            "cost": list(policy.cost(choice)),
        }
        ordered[name] = item["equations"]
        curves[name] = item["curves"]
    a = diagnose.arrays(curves["final"], study.team.law.targets)
    b = diagnose.arrays(issued, study.team.law.targets)
    gap = diagnose.gap(a, b, study.sd)
    if not np.isfinite(gap) or gap > 1e-10:
        raise ArithmeticError("Portable forecast differs from selected model")
    # Do not substitute the original forecast batch for the issued records.
    curves["final"] = issued
    return curves, {
        "stats": stats,
        "equations": ordered,
        "single_event_gap_sd": gap,
        "unique_replays": len(cache),
        "levels": study.team.law.levels,
        "ports": [asdict(v) for v in study.team.law.ports],
    }


def _score(rows, curves, scales):
    results = [
        score.error(r, {"status": "forecast", "predicted": v, "warnings": []}, scales)
        for r, v in zip(rows, curves, strict=True)
    ]
    if any(a["nmse"] is None for a in results):
        raise ValueError("Undefined event NMSE")
    return {
        "nmse": fmean(a["nmse"] for a in results),
        "worst": max(a["nmse"] for a in results),
        "per_target": {k: fmean(a["per_target"][k] for a in results) for k in scales},
        "events": {
            r["trajectory_id"]: a["per_target"]
            for r, a in zip(rows, results, strict=True)
        },
    }


def assess(value, record, rows, study, requests, predictions, proof):
    """Keep unavailable formats in the forecast denominator and mark missing tests."""
    if (
        [r["trajectory_id"] for r in rows] != value["events"]
        or proof != value["evidence"]
        or value["effort"] != run.budget(value["slots"])
        or not rows
        or len(rows) != len(predictions)
    ):
        raise ValueError("Changed training inputs, solver effort or rollout count")
    sd = score._scales(rows)
    issued = [z["predicted"] for z in predictions]
    if value["status"] == "assessed":
        if any(z["fallback"] for z in predictions):
            raise ValueError("A selected model needed a fallback on a training event")
        curves, detail = check_all(study, proof, value, requests, issued)
        reports = {k: value["stages"][k]["review"]["report"] for k in run.STAGES}
        models = {k: predict.rule(value, k) for k in run.STAGES}
        scaled = study.sd
        first = diagnose.arrays(curves["parent"], study.team.law.targets)
        detail["parent_gap_sd"] = diagnose.gap(first, study.expected, scaled)
    else:
        curves = dict.fromkeys(run.STAGES, issued)
        reports = dict.fromkeys(run.STAGES, _score(rows, issued, sd))
        models = dict.fromkeys(run.STAGES)
        detail = {"original_equations": record["equations"]}
    scores = _score(rows, issued, sd)
    best = reports["final"]
    err = max(
        abs(scores["events"][r][n] - best["events"][r][n])
        for r in best["events"]
        for n in sd
    )
    if err > 1e-10:
        raise ArithmeticError("Issued event score differs")
    return {
        "status": value["status"],
        "reason": value.get("reason"),
        "scales": sd,
        "targets": list(sd),
        "group": previous.panel_id(rows),
        "method": record["method"],
        "issued": scores,
        "score_gap": err,
        "reports": reports,
        "models": models,
        "detail": detail,
        "slots": value["slots"],
        "effort": value["effort"],
        "recovery": value["recovery"],
        "profiles": value.get("profiles", {}),
        "anchors": value.get("anchors", []),
        "original_graph": value["original_graph"],
        "final_graph": value["final_graph"],
        "events": [
            {
                "id": r["trajectory_id"],
                "time": r["time"],
                "observed": r["targets"],
                "inputs": r["inputs"],
                "auxiliaries": r["auxiliaries"],
                "covariates": r["covariates"],
                "forecast": {k: curves[k][i] for k in run.STAGES},
                "fallback": predictions[i]["fallback"],
                "flags": predictions[i]["flags"],
            }
            for i, r in enumerate(rows)
        ],
    }


def _job(root, public, name, ref, ledger, models, given, pin):
    registered = run.load(root, ref, ledger, name)
    record, rows, proof, study = run.case(root, public, name, ref)
    requests = [inputs(r) for r in rows]
    model = models["tasks"][name]
    path = root / "models" / ref["public"]
    saved = sealed_read(path / "selection.json")
    if (
        saved["artifact_sha256"] != model["selection"]
        or saved["primary"] != predict.rule(registered, "final")
        or saved["revision"] != registered["artifact_sha256"]
    ):
        raise ValueError("Unbound numerical selection")
    delivered = deliver.read(root, name, ref, models, given, requests)
    directory = root / "audit" / ref["public"]
    key = content_hash([pin, ref, delivered["artifact_sha256"]])
    with _lock(directory):

        def measure():
            return assess(
                registered,
                record,
                rows,
                study,
                requests,
                delivered["predictions"],
                proof,
            )

        locks.stage(directory, "verification", key, measure)
        receipt = sealed_read(directory / "verification.json")
    print("verified", name, len(rows), flush=True)
    return receipt["artifact_sha256"]


def verify(root: Path, public: Path, workers: int = 1):
    refs, ledger, models, given = deliver.index(root)
    dest = root / "audit"
    cold.separate(dest, [public])
    code = identity()
    with _lock(dest):
        config = {
            "models": models["artifact_sha256"],
            "forecasts": given["artifact_sha256"],
        }
        pin = locks.pin(dest, config, code)
        jobs = {
            k: (root, public, k, v, ledger, models, given, pin) for k, v in refs.items()
        }
        stamps = execute(_job, jobs, workers)
        if identity() != code:
            raise ValueError("Changed verification code")
        return sealed_write(
            dest / "manifest.json",
            {
                "plan": pin,
                "training_only": True,
                "receipts": stamps,
                "public": {k: v["public"] for k, v in refs.items()},
            },
        )


def read(root: Path):
    directory = root / "audit"
    archive = sealed_read(directory / "manifest.json")
    cfg = {
        "models": sealed_read(root / "models/manifest.json")["artifact_sha256"],
        "forecasts": sealed_read(root / "issued/manifest.json")["artifact_sha256"],
    }
    if (
        archive["plan"] != cold.check_plan(directory, cfg, identity())
        or not archive["training_only"]
        or archive["public"].keys() != archive["receipts"].keys()
    ):
        raise ValueError("Changed forecast verification")
    table = {}
    for name, tag in archive["public"].items():
        if Path(tag).name != tag or tag in {"", ".", ".."}:
            raise ValueError("Invalid verification path")
        data = sealed_read(directory / tag / "verification.json")
        if data["artifact_sha256"] != archive["receipts"][name]:
            raise ValueError("Changed forecast analysis")
        table[name] = data["value"]
    return archive, table
