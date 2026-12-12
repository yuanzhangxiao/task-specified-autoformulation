"""Compare a frozen search with historical forecasts. No selection or refits."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import discovery_checks as checks
from autoformalism.staged_topology import content_hash
from scripts import run_automatic_construction as search
from scripts.t2_meal_forecast_metrics import event_metrics, summarize_events

# This module is downstream of the training freeze. Best previous forecasts,
# including assisted construction on easy CSTR. Compare both automatic and
# assisted controls there. The same relative allowance applies to each.
REFERENCES = {
    "t2-easy": 0.015611979928775341,
    "cstr-easy": 2.0120499482383544e-8,
    "cstr-hard": 0.0019104488986305844,
    "basin": 2.8075006079711734e-5,
}
EASY_AUTOMATIC = 2.8426905733846608e-8


def _meals(rows, curves, scales, spec):
    """Measure timing, magnitude and late behavior independently of the mean."""
    rates = {r["trajectory_id"]: r["inputs"]["meal_rate_g_per_min"] for r in rows}
    variances = {k: v * v for k, v in scales.items()}
    events = {
        c["trajectory_id"]: event_metrics(
            c["time"],
            rates[c["trajectory_id"]],
            c["observed"],
            c["predicted"],
            variances,
        )
        for c in curves
    }
    rest = spec["evidence"]["quiet_levels"].get("I")
    dips = {}
    if rest is not None:
        for c in curves:
            cutoff = min(rest, c["observed"]["I"][0]) - 1.0
            dips[c["trajectory_id"]] = {
                k: min(c[k]["I"]) < cutoff for k in ("observed", "predicted")
            }
    return {"meals": summarize_events(events), "by_event": events, "insulin_dips": dips}


def _assess(key, job, receipt, contract, leader, validation):
    task = job["task"]
    spec = job["spec"]
    pre = job["preflight"]
    fit = receipt.get("fit", {})
    train = receipt.get("audit", {})
    reasons = pre["reasons"] + train.get("reasons", [])
    features = {"before_fit": pre, "training": train.get("features", {})}
    status = fit.get("status", "excluded_before_fit")
    val = {"nmse": None, "curves": [], "per_target": {}}
    if status == "fitted":
        val = checks.replay(spec, fit, validation, "val", contract)
        reasons.extend("validation " + r for r in val["reasons"])
        features["validation"] = val["features"]
        if val["nmse"] is not None:
            status = "scored"
            if task == "t2-easy":
                features["validation"].update(
                    _meals(validation, val["curves"], fit["scales"], spec)
                )
            elif task == "cstr-easy":
                features["validation"]["earlier_automatic_nmse"] = EASY_AUTOMATIC
        else:
            status = "validation_failed"
    eligible = not reasons and status == "scored"
    ref = REFERENCES[task]
    return {
        "id": key,
        "task": task,
        "family": spec["family"],
        "spec": spec,
        "status": status,
        "chosen": leader == key,
        "eligible": eligible,
        "reasons": reasons,
        "strict_pointwise_excluded": pre.get("strict_pointwise_excluded"),
        "parameters": fit.get("parameters") or {},
        "evaluations": fit.get("evaluations", 0),
        "features": features,
        "curves": val["curves"],
        "training_nmse": train.get("nmse"),
        "validation_nmse": val["nmse"],
        "per_target_nmse": val["per_target"],
        "reference_nmse": ref,
        "matched": eligible and val["nmse"] <= 1.1 * ref,
    }


def score(root: Path) -> dict:
    """Verify the entire frozen training batch before loading any validation event."""
    with _lock(root):
        plan, receipts, frozen = search.verified(root)
        contracts = {t: e["contract"] for t, e in plan["settings"]["inputs"].items()}
        validation = {
            t: search.events(search.PUBLIC / c["benchmark_id"], "val")
            for t, c in contracts.items()
        }
        rows = []
        for key, job in sorted(plan["candidates"].items()):
            task = job["task"]
            rows.append(
                _assess(
                    key,
                    job,
                    receipts.get(key, {}),
                    contracts[task],
                    frozen["leaders"][task],
                    validation[task],
                )
            )
        return sealed_write(
            root / "scores.json",
            {
                "protocol": "automatic-construction-comparison-1",
                "frozen_sha256": frozen["artifact_sha256"],
                "validation": {t: content_hash(r) for t, r in validation.items()},
                "test_data_opened": False,
                "rows": rows,
                "leaders": frozen["leaders"],
                "tolerance": 0.1,
                "earlier_automatic_cstr_easy_nmse": EASY_AUTOMATIC,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=search.ROOT)
    for record in score(parser.parse_args().root)["rows"]:
        print(
            record["id"],
            "*" if record["chosen"] else "-",
            record["validation_nmse"],
            record["reasons"],
        )
