"""Domain-aware rollout and scale-aware response direction for the research editor."""

from __future__ import annotations

import math
import sys
from bisect import bisect_left

from autoformalism.research import candidate_fitting, integrated_forecast
from scripts import orion_signed


def signed(model: dict) -> bool:
    """Preserve any explicit signed release. Missing tags cannot weaken guards."""
    policy = model.get("domain_policy")
    if policy is None:
        if (
            model.get("guarded")
            and "unspecified" in model["contract"]["target_domains"].values()
        ):
            raise ValueError("A guarded signed model needs its domain policy")
        return False
    if policy != orion_signed.engine.POLICY or model.get("guarded") is not True:
        raise ValueError("Invalid domain policy")
    orion_signed.engine.domains(model["contract"])
    return True


def engine_class(model: dict):
    """Only an explicit signed policy can select the signed-domain fitter."""
    return orion_signed.engine.Engine if signed(model) else candidate_fitting._Engine


def predict(model: dict, events: list[dict]) -> list[dict]:
    """Reuse the registered input-only forecast guards of the corresponding engine."""
    if signed(model):
        return orion_signed.predict(model, events)
    return integrated_forecast.predict(model, events)


def direction(pair: dict, curves: dict, sd: float) -> dict:
    """Do not infer a sign from roundoff in subtracting two near-equal levels.

    Use floating-point scale, not a physical-unit cutoff. This numerical
    convention is neither a solver error bound nor a model of observation noise.
    Keep the original signed difference for fitting and reporting.
    """
    if not pair["informative"]:
        return pair
    y = pair["target"]
    t = curves[pair["on"]]["time"]
    i = bisect_left(t, pair["peak_time"])
    if i == len(t) or t[i] != pair["peak_time"]:
        raise ValueError("Extremum time is absent")
    levels = [curves[pair[s]]["predicted"][y][i] for s in ("on", "off")]
    scale = max(abs(x) for x in [sd, pair["observed"], *levels])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Nonfinite or absent response scale")
    margin = 64 * sys.float_info.epsilon * scale
    if 0 < abs(pair["predicted"]) <= margin:
        return dict(
            pair, direction="numerical_zero", sign_ok=False, direction_tolerance=margin
        )
    return pair


def adjust(report: dict, curves: list, scales: dict) -> None:
    """Apply the same direction convention to the numerical solver's objective."""
    table = {r["trajectory_id"]: r for r in curves}
    records = report["contrasts"]["pairs"]
    report["contrasts"]["pairs"] = [
        direction(p, table, scales[p["target"]]) for p in records
    ]
