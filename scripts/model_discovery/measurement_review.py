"""Compare physical interpretations of locked participants without refitting."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import compatibility, evidence, forecast, preparation, units


def orders(record: dict) -> dict:
    """Use exact numbers for decisions. A zero need not have a witness pair."""
    return {
        k: {
            "error": d["error"],
            "exact_error": d["exact_error"],
            "witness": d["pair"],
        }
        for k, d in record["directions"].items()
    }


def assess_coordinate(
    sensor: str, key: str, report: dict, fit: dict, unit: dict, limit: float | None
) -> dict:
    """Test nested calibration classes at a common, externally declared tolerance."""
    out = {"positive_scale": unit["status"]}
    if unit["relaxed"] is None:
        return out
    try:
        bounds = compatibility._located(
            report["events"],
            report["lengths"],
            fit["primary"]["coordinates"][key],
            fit["refined"]["coordinates"][key],
            report["observations"][sensor],
        )
    except (FloatingPointError, OverflowError):
        return out | {"monotone": "interval_range_unavailable"}
    for kind in ("fixed", "relaxed"):
        scale = unit[kind]
        either = orders(bounds[kind])
        if Fraction(either["increasing"]["exact_error"]) > Fraction(
            scale["error"]["exact"]
        ):
            raise ArithmeticError("Positive rescaling must preserve order")
        out[kind] = {
            "positive_scale": scale,
            "monotone": either,
        }
    if not unit["fixed"]["informative"] or limit is None:
        return out | {"monotone": unit["status"]}
    eps = Fraction(limit)
    for kind in ("fixed", "relaxed"):
        entry = out[kind]
        choices = [
            direction
            for direction, data in entry["monotone"].items()
            if Fraction(data["exact_error"]) <= eps
        ]
        entry["compatible_directions"] = choices
        if unit[kind]["query"]["possible"] and "increasing" not in choices:
            raise ArithmeticError("Inconsistent nested observation models")
    if out["fixed"]["compatible_directions"]:
        status = "compatible_at_fixed_samples"
    elif out["relaxed"]["compatible_directions"]:
        status = "sensitive_to_resolution"
    else:
        status = "incompatible_under_bands"
    return out | {"monotone": status}


def compare(report: dict, tag: str, limits: dict) -> dict:
    """Only independently linked participants can support a measurement claim."""
    model = report["models"][tag]
    check = units.assess(report, model, limits)
    if check["status"] != "ready":
        return check
    comparison = {}
    for sensor, row in check["sensors"].items():
        limit = limits.get(sensor)
        hypotheses = {
            key: assess_coordinate(sensor, key, report, model, role, limit)
            for key, role in row["coordinates"].items()
        }
        comparison[sensor] = {
            "positive_scale": row["conditional"],
            "allowed_absolute_error": limit,
            "participants": hypotheses,
        }
    return {"status": "ready", "sensors": comparison}


def command(args) -> dict:
    """Add optional sensor claims to a read-only scientific review."""
    if not args.audit and args.limits is not None:
        raise ValueError("A tolerance requires an independently linked sensor audit")
    training, result = forecast.model(args.packet, args.root, args.pin)
    dossier = ids.read(args.root / "interpretation.json", args.interpretation)
    plan = preparation.assess(training)
    # Report proposal provenance from this same verified selection, separately
    # from the scientific findings and any later measurement evidence.
    metadata = {"preparation": plan}
    if "language" in result:
        metadata["language"] = result["language"]
    if not args.audit:
        return evidence.review(result, dossier) | metadata
    source, pin = args.audit
    panel = ids.read(Path(source) / "sensors.json", pin)
    base = evidence.review(result, dossier, panel) | metadata
    limits = units.allowances(args.limits, pin, set(panel["observations"]))
    found = {k for items in dossier["mapping"].values() for k in items.values()}
    if found != panel["models"].keys():
        raise ValueError("Different measurement roster")
    comparisons = {k: compare(panel, k, limits) for k in sorted(found)}
    for k, checks in comparisons.items():
        checks["affine_coordinates"] = preparation.extend(
            plan, panel, panel["models"][k], checks
        )
    for method, roles in dossier["mapping"].items():
        for role, tag in roles.items():
            base["strategies"][method][role]["observation_models"] = comparisons[tag]
    base["measurement_scope"] = {
        "conditional_on": "fitted_trajectories",
        "calibration": "all_extra_readings",
        "intervals": "numerical_sensitivity_only",
        "identity_established_by_compatibility": False,
        "selection_uses_measurements": False,
    }
    return base
