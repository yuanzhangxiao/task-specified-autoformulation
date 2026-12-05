"""Fit a fixed-rate ODE while preserving previously passing upper excursion limits."""

from __future__ import annotations

import numpy as np

from autoformalism.research import witness_endpoint_fit as ep
from autoformalism.research.witness_quadratic_fit import Problem
from scripts import audit_endpoint_fraction_ceiling as lp


def _observed(problem: Problem, key: str) -> dict | None:
    event = problem.events[key]
    score = ep.measure_shape(event.time, event.target, event.target, problem.scale)
    if score["features"]["excursion"] is None:
        return None
    w = score["witnesses"]
    return {
        "event": key,
        "observed_range": w["observed_range"],
        "tolerance": w["level_tolerance"],
    }


def range_constraints(problem: Problem, parent_panel: dict) -> list[dict]:
    """Inherit upper bounds only where the parent passed the full excursion check."""
    panel = parent_panel["events"]
    if set(panel) != set(problem.events) or any(
        not k.startswith("train_") for k in panel
    ):
        raise ValueError("Expected the complete parent fitting panel")
    ranges = []
    for key, row in sorted(panel.items()):
        if "error" in row:
            continue
        passed, observed = row["features"]["excursion"], _observed(problem, key)
        if (passed is None) != (observed is None) or (
            passed is not None and type(passed) is not bool
        ):
            raise ValueError(
                "Excursion applicability differs from the fitting observations"
            )
        if passed:
            ranges.append(observed)
    return ranges


def _validate(problem, endpoints, ranges):
    ep._validate(problem, endpoints)
    seen = set()
    for req in ranges:
        key = req["event"]
        if (
            key in seen
            or key not in problem.events
            or not key.startswith("train_")
            or _observed(problem, key) != req
        ):
            raise ValueError("Duplicate or inconsistent fitting excursion bound")
        seen.add(key)


def audit_ranges(ranges, forecasts):
    """Use the upper half of the registered sampled excursion check on ODE forecasts."""
    rows = []
    for req in ranges:
        actual = float(np.ptp(forecasts[req["event"]]))
        rows.append(
            req
            | {
                "predicted_range": actual,
                "passed": bool(
                    np.isfinite(actual)
                    and actual - req["observed_range"] <= req["tolerance"]
                ),
            }
        )
    return {
        "applicable": bool(rows),
        "passed": all(r["passed"] for r in rows),
        "rows": rows,
    }


def _extend(a, h, rhs, design, offset, ranges, *, relax=False):
    """Add one free lower level per event to bound its forecast range."""
    n, m = a.shape[1], len(ranges)
    blocks = [np.pad(h, ((0, 0), (0, m)))]
    limits = [rhs]
    for i, req in enumerate(ranges):
        k = req["event"]
        width = req["observed_range"] + req["tolerance"]
        rows = np.zeros((len(offset[k]), n + m))
        rows[:, : design[k].shape[1]] = design[k]
        rows[:, n + i] = -1.0
        origin = offset[k][0] - offset[k]
        upper = -origin - (np.nextafter(width, np.inf) if relax else width)
        blocks.extend((rows, -rows))
        limits.extend(
            (np.nextafter(origin, -np.inf), np.nextafter(upper, -np.inf))
            if relax
            else (origin, upper)
        )
    return np.pad(a, ((0, 0), (0, m))), np.vstack(blocks), np.concatenate(limits)


def _base_rows(problem, endpoints, design, offset, bounds, term, pair):
    canceled = ep.product._validate_bounds(problem, bounds)
    if not endpoints and not bounds and not problem.turns:
        h, rhs = np.empty((0, next(iter(design.values())).shape[1])), np.empty(0)
    else:
        h, rhs = ep._rows(
            problem, endpoints, design, offset, bounds, canceled, term, *pair
        )
    return h, rhs, canceled


def fraction_certificate(problem, term, rates, endpoints, ranges, bounds):
    """Certify the maximum common fraction with fixed rates and relaxed shape checks.

    A dual/Farkas row combination is checked exactly on the tabulated design.
    The new range rows count only sample knots; all envelope levels are free.
    """
    _validate(problem, endpoints, ranges)
    term = ep.product.direct._pair_spec(problem, term)
    _, _, design, offset, a, _ = ep._design(problem, *rates, term)
    h, rhs, canceled = _base_rows(
        problem, endpoints, design, offset, bounds, term, rates
    )
    if not bounds or not all(canceled):
        return {
            "status": "unresolved",
            "upper_fraction": None,
            "reason": "no_canceling_signed_contrast",
        }
    a, h, rhs = ep.quiet._joint_design(a, h, rhs, design, offset, problem.quiet)
    _, h, rhs = _extend(a, h, rhs, design, offset, ranges, relax=True)
    labels = [
        f"{r['event']}/{r['feature']}/{side}"
        for r in endpoints
        for side in ("low", "high")
    ]
    for i, r in enumerate(problem.turns, start=len(labels)):
        rhs[i] = np.nextafter(rhs[i] - 1e-8 * r["minimum_change"], -np.inf)
        labels.append(f"{r['event']}/turn/{r['first']}-{r['last']}")
    fraction = np.zeros(len(rhs))
    for i, r in enumerate(bounds, start=len(labels)):
        rhs[i] = 0.0
        fraction[i] = np.nextafter(
            r["minimum_change"] * (1 - lp.prior.screen.FIT_MARGIN_SLACK), 0.0
        )
        labels.append(f"contrast/{'rise' if r['sign'] > 0 else 'fall'}/{r['index']}")
    for r in problem.quiet:
        for side in ("point_low", "point_high", "range_low", "range_high"):
            labels.extend(
                f"{r['event']}/quiet/{side}/{i}"
                for i in range(len(r["observed_values"]))
            )
    for r in ranges:
        for side in ("low", "high"):
            labels.extend(
                f"{r['event']}/excursion/{side}/{i}"
                for i in range(len(design[r["event"]]))
            )
    return lp.certificate(np.column_stack((-h, fraction)), -rhs, labels)


def _forecasts(problem, model):
    return {
        k: ep.product.forecast(
            model,
            e.time,
            e.target[0],
            dict(zip(model["names"], e.signals.T, strict=True)),
        )
        for k, e in problem.events.items()
    }


def _audit(problem, curves, endpoints, ranges, bounds):
    return {
        "quiet_audit": ep.quiet.audit_quiet(problem.quiet, curves),
        "contrast_audit": ep.product._contrast_audit(bounds, curves),
        "endpoint_audit": ep.audit_endpoints(problem, endpoints, curves),
        "range_audit": audit_ranges(ranges, curves),
        "audit": ep.product.audit_turns(problem.turns, curves),
    }


def _passed(audits):
    # The legacy turn audit uses passed=False for a panel with no obligations.
    return all(v["passed"] or not v["applicable"] for v in audits.values())


def _loss(problem, curves):
    return float(
        np.mean(
            [
                np.mean(((curves[k] - e.target) / problem.scale) ** 2)
                for k, e in problem.events.items()
            ]
        )
    )


def _reuse(problem, old, pair, term, bounds, endpoints, ranges):
    if old is None or old["status"] != "conditional_optimum":
        return None
    model = old["model"]
    matrix, coefficients = ep.product.family._structure(model, model["names"])
    if (
        [old["feedback"], old["decay"]] != list(pair)
        or model["decay"] != pair[1]
        or model["target"] != problem.model["target"]
        or model["kind"] != problem.model["kind"]
        or model["input_centers"] != problem.model["input_centers"]
        or not np.array_equal(matrix, problem.matrix)
        or not np.isclose(matrix[1] @ coefficients, pair[0], rtol=1e-12, atol=1e-14)
        or any(
            {k: model[t][k] for k in term} != term
            for t in ("quadratic", "quadratic_memory")
        )
        or model["drivers"] != problem.model["drivers"]
        or model["names"] != problem.model["names"]
        or [r["event"] for r in old["endpoint_audit"]["rows"]]
        != [r["event"] for r in endpoints]
        or [
            {k: r[k] for k in b}
            for b, r in zip(bounds, old["contrast_audit"]["rows"], strict=True)
        ]
        != list(bounds)
    ):
        raise ValueError("Source fit differs from the requested fixed-rate problem")
    curves = _forecasts(problem, model)
    audits = _audit(problem, curves, endpoints, ranges, bounds)
    if any(
        old[k] != v for k, v in audits.items() if k != "range_audit"
    ) or not np.isclose(
        old["train_nmse"], _loss(problem, curves), rtol=1e-11, atol=1e-14
    ):
        raise ValueError("Source fit disagrees with original-equation replay")
    if _passed(audits):
        return old | {
            "range_audit": audits["range_audit"],
            "range_fit_source": "replayed_endpoint_optimum",
        }
    return None


def _range_cuts(ranges, design, offset, x, pad):
    """Separate the single largest pairwise range violation per fitting event."""
    for req in ranges:
        k = req["event"]
        curve = offset[k] + design[k] @ x
        low, high = int(np.argmin(curve)), int(np.argmax(curve))
        width = req["observed_range"] + req["tolerance"]
        if curve[high] - curve[low] > width - pad:
            yield (
                (k, "excursion", low, high),
                design[k][low] - design[k][high],
                offset[k][high] - offset[k][low] - width,
            )


def _fit(problem, pair, term, endpoints, ranges, bounds):
    base, basis, design, offset, a, b = ep._design(problem, *pair, term)
    h, rhs, _ = _base_rows(problem, endpoints, design, offset, bounds, term, pair)

    def solve(obj, matrix, limits, pad, form):
        inf = np.full(obj.shape[1], np.inf)
        sol, _, cert = ep.product.profile.constrained_least_squares(
            obj, b, -inf, inf, matrix, -limits - pad, np.finfo(float).max
        )
        x = sol[: a.shape[1]]
        status = "conditional_optimum" if pad == 0 else "interior_replay"
        theta = base + basis @ x[:-4]
        model = problem.model | {
            "terms": [
                t | {"coefficient": float(z)}
                for t, z in zip(problem.model["terms"], theta, strict=True)
            ],
            "gain": float(x[-4]),
            "latent_initial": float(x[-3]),
            "decay": pair[1],
            "quadratic": term | {"coefficient": float(x[-2])},
            "quadratic_memory": term | {"coefficient": float(x[-1])},
            "optimizer_status": status,
        }
        curves = _forecasts(problem, model)
        for k, y in curves.items():
            tol = 2e-9 * max(1.0, problem.scale, float(np.max(abs(y))))
            if not np.allclose(y, offset[k] + design[k] @ x, rtol=0, atol=tol):
                raise ArithmeticError(
                    "Range-constrained design disagrees with original ODE replay"
                )
        model["train_nmse"] = loss = _loss(problem, curves)
        if not np.isfinite(loss):
            raise ArithmeticError("Nonfinite original-equation fitting loss")
        audits = _audit(problem, curves, endpoints, ranges, bounds)
        receipt = {
            k: cert[k]
            for k in (
                "normalized_kkt_residual",
                "complementarity_residual",
                "kkt_tolerance",
                "primal_tolerance",
                "cutting_plane_solves",
                "iterations",
                "design_rank",
                "constraints",
            )
        }
        return (
            {
                "status": status,
                "train_nmse": loss,
                "model": model,
                **audits,
                "certificate": receipt | {"constraint_form": form, "safety_pad": pad},
            },
            x,
            _passed(audits),
        )

    # First work in the smaller parameter space. A relaxed optimum satisfying
    # every original sample-pair inequality is an optimum of the full problem.
    cuts = {}
    reason = "separation_limit"
    for pad in (0.0, 1e-9 * problem.scale):
        for _ in range(24):
            m, lim = h, rhs
            if cuts:
                vectors, values = zip(*cuts.values(), strict=True)
                m, lim = np.vstack((h, *vectors)), np.r_[rhs, values]
            try:
                if pad == 0 and ep.product.profile._phase_one(m, lim, a) == 2:
                    return {"status": "conditional_lp_infeasible", "lp_status": 2}
                fitted, x, passed = solve(a, m, lim, pad, "separated_sample_pairs")
            except ep.product.profile.NUMERIC_ERRORS as exc:
                reason = str(exc)
                break
            if passed:
                return fitted
            count = len(cuts)
            for label, row, value in (
                *ep.quiet._largest_cuts(problem.quiet, design, offset, x, pad),
                *_range_cuts(ranges, design, offset, x, pad),
            ):
                cuts[label] = (row, value)
            if len(cuts) == count:
                reason = "original_forecast_boundary"
                break
    obj, m, lim = ep.quiet._joint_design(a, h, rhs, design, offset, problem.quiet)
    obj, m, lim = _extend(obj, m, lim, design, offset, ranges)
    phase = ep.product.profile._phase_one(m, lim, obj)
    if phase == 2:
        return {"status": "conditional_lp_infeasible", "lp_status": 2}
    if phase == 0:
        for pad in (0.0, 1e-9 * problem.scale):
            try:
                fitted, _, passed = solve(obj, m, lim, pad, "auxiliary_lower_levels")
            except ep.product.profile.NUMERIC_ERRORS as exc:
                reason = str(exc)
                continue
            if passed:
                return fitted
    return {"status": "unresolved", "reason": reason, "lp_status": phase}


def fit_cell(
    problem: Problem,
    feedback: float,
    decay: float,
    term,
    *,
    endpoints=(),
    ranges=(),
    contrast_bounds=(),
    incumbent=None,
) -> dict:
    """Minimize whole-event loss under upper ranges and the original protections."""
    if not ranges:
        result = ep.fit_cell(
            problem,
            feedback,
            decay,
            term,
            endpoints=endpoints,
            contrast_bounds=contrast_bounds,
        )
        if "model" in result:
            result["range_audit"] = audit_ranges((), {})
        return result | {"range_fit_source": "endpoint_only"}
    _validate(problem, endpoints, ranges)
    term = ep.product.direct._pair_spec(problem, term)
    bounds = tuple(contrast_bounds)
    ep.product._validate_bounds(problem, bounds)
    pair = (float(feedback), float(decay))
    if problem.model["kind"] != "lag" or not np.isfinite(pair).all() or decay <= 0:
        raise ValueError(
            "Expected a one-memory model and finite rates with positive decay"
        )
    saved = _reuse(problem, incumbent, pair, term, bounds, endpoints, ranges)
    if saved is not None:
        return saved
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = _fit(problem, pair, term, endpoints, ranges, bounds)
    except ep.product.profile.NUMERIC_ERRORS as exc:
        result = {"status": "unresolved", "reason": str(exc)}
    return result | {
        "feedback": pair[0],
        "decay": pair[1],
        "range_fit_source": "range_constrained_solve",
    }
