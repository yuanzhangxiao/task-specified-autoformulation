"""Exact release-2 binding and singleton replay for the optional guard."""

from __future__ import annotations

from math import isclose, isfinite

import numpy as np

from autoformalism.staged_topology import content_hash

from . import basis, flow, flow_solve, pipeline, portable, release

LEGACY = ("protected", "signed")
PORTABLE = ("portable", "continuous")
FIXED_AUDIT = 3 * portable.POLICY["verify"]
FAILURES = (
    ArithmeticError,
    ValueError,
    TypeError,
    AttributeError,
    KeyError,
    IndexError,
    RuntimeError,
    np.linalg.LinAlgError,
)


def issued(export: dict) -> tuple[dict, list[dict]]:
    """Require the original, issued top-level export and its inner receipt."""
    if (
        not isinstance(export, dict)
        or not release._verified(export)
        or export.get("protocol") != pipeline.VERSION
        or export.get("training_only") is not True
        or export.get("route") not in ("original", "warning")
        or export.get("semantics") != content_hash(pipeline.implementation())
    ):
        raise ValueError("unissued_or_invalid_export")
    choice = export["choice"]
    if not release._verified(choice) or any(
        export[k] != choice[k] for k in ("engine", "public", "route", "reason")
    ):
        raise ValueError("choice_binding_failed")
    route = choice["engine"]
    if route in LEGACY:
        if not choice["graph_review"]["admissible"] or choice.get("alternatives"):
            raise ValueError("legacy_graph_or_alternatives")
        return choice, [choice["model"]]
    if route not in PORTABLE or not isinstance(choice["alternatives"], list):
        raise ValueError("invalid_engine_or_alternatives")
    module = portable if route == "portable" else flow
    if choice["semantics"] != content_hash(module.implementation()):
        raise ValueError("changed_model_semantics")
    return choice, [choice["model"], *choice["alternatives"]]


def domains(engine: str, model: dict) -> dict[str, str]:
    """Only a portable omission or an explicit legacy permission is unrestricted."""
    contract = model["contract"]
    names = contract["targets"]
    if not names or len(names) != len(set(names)):
        raise ValueError("invalid_targets")
    if engine in LEGACY:
        values = contract["target_domains"]
        if (
            set(values) != set(names)
            or not set(values.values()) <= {"unspecified", "nonnegative", "positive"}
            or (engine == "protected" and "unspecified" in values.values())
        ):
            raise ValueError("unknown_legacy_domain")
        return values
    stated = contract["domains"]
    if not set(stated) <= set(names) or not set(stated.values()) <= {
        "positive",
        "nonnegative",
        "unrestricted",
    }:
        raise ValueError("unknown_portable_domain")
    return {y: stated.get(y, "unrestricted") for y in names}


def validate(values, domain: str) -> None:
    """Strict in the units supplied. No tolerance for a negative reported sample."""
    x = np.asarray(values, dtype=float)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("nonfinite_output")
    if (domain == "positive" and x.min() <= 0) or (
        domain == "nonnegative" and x.min() < 0
    ):
        raise ValueError("output_domain_violation")


def _fixed_grid(model: dict, event: dict, limits: dict) -> None:
    """Check both the release grid and a nested grid covering interval thirds."""
    for stride in (portable.POLICY["verify"], FIXED_AUDIT):
        grid = basis.grid(event, model["contract"], stride)
        basis.solve(grid, model["equations"], model["settings"], model["contract"])
        for y, bound in limits.items():
            validate(grid.signals[y], bound)


def _continuous_grid(model: dict, event: dict, limits: dict) -> None:
    """Apply literal signs on the solver's intermediate grid in output units."""
    info = model["settings"]
    data = flow_solve.batch(model["contract"], info, [event])
    # Same resolution as the issued singleton. Reject a changed solver regime.
    steps = max(
        flow_solve.POLICY["verify"],
        int(np.ceil(info["max_rate"] * data.delta.max() * 2)),
    )
    if steps > 256:
        raise ValueError("unverified_forecast_step")
    params = flow_solve.parameters(model["equations"], info)[0]
    _, trace = flow_solve.Engine(model, data, steps, gradient=False).run(params)
    for j, y in enumerate(model["contract"]["targets"]):
        validate(trace[j] * info["scale"][y], limits[y])


def singleton(choice: dict, model: dict, alternative: int, event: dict) -> dict:
    """Obtain exactly the issued singleton forecast. Fail the whole call on error."""
    engine = choice["engine"]
    limits = domains(engine, model)
    if (
        not isinstance(event, dict)
        or set(event) != {"initial", "inputs", "time", "covariates", "auxiliaries"}
        or set(event["initial"]) != set(limits)
    ):
        raise ValueError("forecast_layout")
    if engine in PORTABLE:
        for y, domain in limits.items():
            validate([event["initial"][y]], domain)
    if engine == "continuous":
        (result,) = flow.predict(choice, [event], alternative=alternative)
    else:
        (result,) = release.forecast(choice, [event], alternative=alternative)
    if set(result) != set(limits):
        raise ValueError("forecast_targets")
    for y, domain in limits.items():
        values = result[y]
        if np.shape(values) != (len(event["time"]),) or not all(
            type(v) in (float, int) and isfinite(v) for v in values
        ):
            raise ValueError("forecast_shape_or_finiteness")
        validate(values, domain)
        if engine in PORTABLE and not isclose(
            values[0], event["initial"][y], rel_tol=2e-15
        ):
            raise ValueError("measured_start_mismatch")
    if engine in PORTABLE and set(limits.values()) != {"unrestricted"}:
        if engine == "portable":
            _fixed_grid(model, event, limits)
        else:
            _continuous_grid(model, event, limits)
    return result
