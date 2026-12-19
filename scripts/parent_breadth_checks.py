"""Guarded training-only evaluation for the breadth experiment.

A discovery score never authorizes a forecast. Finalists go through the
original guarded two-start fit, one bounded recovery and independent replay.
No previous choice, locked forecast or automatic advice can be superseded.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import candidate_fitting as fitting
from autoformalism.research import feedback_windows, fit_protection, response_shape
from autoformalism.staged_topology import content_hash
from scripts import continue_guarded_response as protection
from scripts import forecast_domain, protected_response, training_actions
from scripts import run_integrated_training as engine


def probe(packet: dict, spec: dict, start: int, cap: int) -> dict:
    """Rank an inexpensive pooled checkpoint only on its finer-grid replay."""
    contract, train = packet["contract"], packet["train"]
    support = fitting.analyze_support(contract, spec, train)
    if (
        packet["blockers"]
        or support["missing_inputs"]
        or support["missing"]
        or engine.integrated_roster.forbidden_uses(contract, spec)
    ):
        raise ValueError("Unscreened variant")
    search = fitting._Engine(contract, spec, train, support, 100)
    w = fitting.weights(search.rows, search.names, [], [])
    shot = search.search(search.starts[start], w, cap)
    replay = search.replay(shot)
    if shot["calls"] > cap:
        raise ValueError("Probe exceeded allowance")
    return {
        "start": start,
        "cap": cap,
        "calls": shot["calls"],
        "stop": shot["stop"],
        "replay_reasons": shot.get("replay_reasons", []),
        "nmse": replay[1]["nmse"] if replay else None,
        "per_target": replay[1]["per_target"] if replay else {},
    }


def _paired(curves: list[dict], report: dict) -> dict[str, float]:
    """Measure every receiving output, including its own two signed extrema."""
    rows = {r["trajectory_id"]: r for r in curves}
    losses = {}
    for pair in report["response_shape"]["pairs"]:
        a, b = (rows[pair[k]] for k in ("on", "off"))
        start = pair["start"]
        key = "/".join(pair[k] for k in ("driver", "target", "on", "off")) + f"/{start}"
        target = pair["target"]
        focal = np.subtract(a["observed"][target], b["observed"][target])[start:]
        for name, scale in report["fit"]["scales"].items():
            truth, pred = (
                np.subtract(a[k][name], b[k][name])[start:] / scale
                for k in ("observed", "predicted")
            )
            err = pred - truth
            prefix = key + "/" + name + "/"
            losses[prefix + "waveform"] = float(np.mean(err**2))
            losses[prefix + "focal"] = float(err[np.argmax(abs(focal))] ** 2)
            for side, idx in (("max", np.argmax), ("min", np.argmin)):
                losses[prefix + side] = float(err[idx(truth)] ** 2)
                losses[prefix + "predicted_" + side] = float(
                    (pred[idx(pred)] - truth[idx(truth)]) ** 2
                )
            if np.max(abs(truth)) > 0:
                for label, region in response_shape._phases(truth).items():
                    losses[prefix + "phase_" + label] = float(np.mean(err[region] ** 2))
    return losses


def _checks(packet: dict, spec: dict, result: dict, original: dict) -> dict:
    """Verify admission and guard both the cold and continued pooled references."""
    train, contract, fit = packet["train"], packet["contract"], result["fit"]
    report = engine.integrated_recovery._selected(result)
    curves = result["curves"]
    evidence = feedback_windows.assess(report, curves, fit["scales"], train=train)
    paired = _paired(curves, report)
    failures = []
    if report["response_shape"]["status"] == "mismatch":
        failures.append("unresolved required response shape")
    if forecast_domain.check(contract, spec, fit, train):
        failures.append("dense domain replay")
    model = {
        "status": "selected",
        "contract": contract,
        "spec": spec,
        "fit": fit,
        "guarded": True,
        "layout": {
            k: sorted(v)
            for k, v in engine.integrated_forecast.inputs(train[0]).items()
            if k != "time"
        },
    }
    model["artifact_sha256"] = content_hash(model)
    replay = engine.integrated_forecast.predict(
        model, [engine.integrated_forecast.inputs(r) for r in train]
    )
    if replay != [r["predicted"] for r in curves]:
        raise ValueError("Initial-only replay differs")
    e = protected_response._engine(contract, spec, train, 100, fit["rk4_substeps"])
    references = [result]
    if "continued_from" in result and original["fit"] is not None:
        references.append(original)
    for ref in references:
        attempts = [
            a for a in ref["attempts"] if a["stage"] == "pooled" and "report" in a
        ]
        anchors = [min(attempts, key=fitting._rank)["report"]]
        if ref is not result:
            anchors.append(engine.integrated_recovery._selected(ref))
        for anchor in anchors:
            failures.extend(protection._losses(anchor, report))
            if not paired:
                continue
            failures.extend(protection.guards.losses(e, anchor, report))
            prior = e.replay({"parameters": anchor["fit"]["parameters"]})
            if prior is None:
                failures.append("reference replay failed")
                continue
            before = _paired(prior[1]["curves"], anchor)
            if before.keys() != paired.keys():
                raise ValueError("Paired comparison changed")
            failures.extend(
                k for k, v in paired.items() if v > before[k] + fit_protection.ROUND_OFF
            )
    return {
        "violations": sorted(set(failures)),
        "paired": paired,
        "window": evidence["selection"],
        "events": report["events"],
    }


def deep(
    root: Path, packet: dict, spec: dict, cap: int, pin: str, *, progress: bool = False
) -> dict:
    """Reserve two starts for the original and retry, including repair fits."""
    per_start = min(2000, cap // 2)
    retry = per_start // 4
    policy = engine._policy(1, per_start - retry, joint=True, guarded=True)
    policy["retry_calls_per_start"] = retry
    if progress:
        policy["progress_fitting"] = engine.fit_progress.POLICY
    if retry < 6:
        raise ValueError("Insufficient budget for bounded retry")
    chosen, row = engine._fit(root, "model", pin, packet, spec, policy)
    if row["search_calls"] > cap:
        raise ValueError("Deep fit exceeded allowance")
    checks = {}
    if not row["admission"]:
        original = sealed_read(root / "fits/model.json")["result"]
        if content_hash(original) != row["original_sha256"]:
            raise ValueError("Changed original receipt")
        checks = _checks(packet, spec, chosen, original)
    return {
        "cap": cap,
        "per_start": policy["calls_per_start"],
        "retry_per_start": retry,
        "calls": row["search_calls"],
        "retry_calls": row["retry_calls"],
        "sensitivity_calls": row["sensitivity_calls"],
        "recovery": row["recovery"],
        "routing": training_actions.candidate(row),
        "admission": row["admission"],
        "checks": checks,
        "eligible": bool(checks) and not checks["violations"],
        "parameters": row["parameters"],
        "nmse": row["nmse"],
        "per_target": chosen["per_target"],
        "fit_sha256": content_hash(chosen),
        **({"progress": row["progress"]} if progress else {}),
    }
