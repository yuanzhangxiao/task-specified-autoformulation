"""Training-only gain projection and replay for a separated input response."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from autoformalism.research import candidate_fitting as fitting
from autoformalism.research import (
    common_construction,
    decay_conflict,
    decay_revision,
    fit_protection,
)
from autoformalism.research.input_contrast_revision import POLICY
from autoformalism.research.response_area import Area
from autoformalism.research.revision_search import PEAK_SHARE
from autoformalism.staged_topology import content_hash


def fit_gains(
    base,
    columns,
    observed,
    rest,
    off,
    scales,
    caps,
    *,
    start: int,
    area: Area | None = None,
):
    """Fit local gains jointly under target-wise waveform, peak and event caps."""
    if not 1 <= start < observed.shape[1] or columns.shape[:2] != observed.shape:
        raise ValueError("Invalid comparison window or gain design")
    signal = (observed - rest)[:, start:]
    rows = np.arange(len(signal))
    idx = np.argmax(abs(signal), axis=1)
    peak = signal[rows, idx]
    energy = (signal**2).sum(axis=1)
    if np.any(energy == 0) or np.any(caps <= 0):
        raise ValueError("Uninformative comparison or unscaled event")

    def sums(e, j):
        return np.einsum("ij,ijk->ik", e, j)

    def evaluate(z):
        y = base + columns @ z
        err = y - observed
        residual = (y - off)[:, start:] - signal
        jac = columns[:, start:, :]
        wave = np.sum(residual**2, axis=1) / energy
        level = (residual[rows, idx] / peak) ** 2
        mse = np.sum(err[:, 1:] ** 2, axis=1)
        grad = 2 * sums(residual, jac) / energy[:, None]
        level_grad = 2 * jac[rows, idx] * (residual[rows, idx] / peak**2)[:, None]
        dmse = 2 * sums(err[:, 1:], columns[:, 1:, :])
        limit = (scales**2) * (observed.shape[1] - 1) * caps
        constraints = np.r_[
            (POLICY["max_relative_rmse"] - 0.005) ** 2 - wave,
            (POLICY["max_relative_peak_error"] - 0.005) ** 2 - level,
            1.0 - 1.0e-5 - mse / limit,
        ]
        gradients = -np.vstack((grad, level_grad, dmse / limit[:, None]))
        if area is not None:
            ch = area.channel
            samples = area.samples
            if samples.start != start:
                raise ValueError("Inconsistent area window")
            native_error = (y[ch] - off[ch]) - (observed[ch] - rest[ch])
            margin = area.slacks(
                np.column_stack((native_error[samples], columns[ch, samples]))
            )
            constraints = np.r_[constraints, margin[:, 0]]
            gradients = np.vstack((gradients, margin[:, 1:]))
        return (
            float(np.mean((1 - PEAK_SHARE) * wave + PEAK_SHARE * level)),
            np.mean((1 - PEAK_SHARE) * grad + PEAK_SHARE * level_grad, axis=0),
            constraints,
            gradients,
        )

    result = minimize(
        lambda z: evaluate(z)[:2],
        np.zeros(columns.shape[-1]),
        jac=True,
        method="SLSQP",
        constraints={
            "type": "ineq",
            "fun": lambda z: evaluate(z)[2],
            "jac": lambda z: evaluate(z)[3],
        },
        options={"ftol": 1e-10, "maxiter": 150},
    )
    if not result.success or min(evaluate(result.x)[2]) < -1e-8:
        raise ArithmeticError("Joint gain fit did not reach the requested accuracy")
    return result.x, result.nfev


def _fit_local(
    e,
    proposal: dict,
    comparison: dict,
    anchors: list[dict],
    *,
    fixed_time: float | None = None,
    area: Area | None = None,
) -> dict:
    """Profile a single rate using simulated directions, then protect all outputs."""
    indices = {row.trajectory_id: j for j, row in enumerate(e.rows)}
    i, j = indices[comparison["on"]], indices[comparison["off"]]
    start = comparison["start"]
    observed, rest = [np.array([e.rows[n].targets[k] for k in e.names]) for n in (i, j)]
    signal = (observed - rest)[:, start:]
    energy = np.linalg.norm(signal, axis=1)
    if np.any(energy <= POLICY["signal_floor_sd"] * e.scale * np.sqrt(signal.shape[1])):
        raise ValueError("insufficient paired evidence on one or more outputs")
    params = proposal["parameters"]
    gains = proposal["gains"]
    log_rate = proposal["rate_parameter"]
    target = e.names.index(comparison["target"])
    calls = 0

    def simulate(idx, p):
        nonlocal calls
        calls += 1
        return e.model.run([e.records[idx]], e.vector(p))[0][0]

    off = simulate(j, params)

    def design(p, keys):
        base = simulate(i, p)
        columns = np.stack(
            [simulate(i, p | {g: p[g] + 1.0}) - base for g in keys], axis=2
        )
        return base, columns

    def profile(z):
        p = params | {log_rate: float(z)}
        keys = proposal["target_gains"]
        base, x = design(p, keys)
        a = x[target, start:]
        residual = (base - off)[target, start:] - signal[target]
        delta, _, rank, _ = np.linalg.lstsq(a, -residual, rcond=None)
        if rank < len(keys):
            raise ArithmeticError("dependent response directions")
        values = p | {k: float(p[k] + v) for k, v in zip(keys, delta, strict=True)}
        return float(np.linalg.norm(residual + a @ delta) / energy[target]), values

    dt = comparison["step"]
    span = e.rows[i].time[-1] - e.rows[i].time[0]
    if fixed_time is None:
        fit = minimize_scalar(
            lambda z: profile(z)[0],
            method="bounded",
            bounds=(-math.log(span), -math.log(dt)),
            options={"maxiter": 80, "xatol": 1e-9},
        )
        if not fit.success:
            raise ArithmeticError("response time unresolved")
        coordinate, evaluations = fit.x, fit.nfev
    else:
        if not dt <= fixed_time <= span:
            raise ValueError("Response time outside the search interval")
        coordinate, evaluations = -math.log(fixed_time), 1
    wave, p = profile(coordinate)
    base, x = design(p, gains)
    norms = np.linalg.norm(
        (x[:, start:, :] / energy[:, None, None]).reshape(-1, len(gains)), axis=0
    )
    if np.any(norms <= 0) or not np.isfinite(norms).all():
        raise ArithmeticError("unresolved gain directions")
    caps = np.array(
        [
            min(
                fit_protection.limits(a)["events"][comparison["on"]][k] for a in anchors
            )
            + fit_protection.ROUND_OFF
            for k in e.names
        ]
    )
    delta, iterations = fit_gains(
        base, x / norms, observed, rest, off, e.scale, caps, start=start, area=area
    )
    values = p | {k: float(p[k] + v) for k, v in zip(gains, delta / norms, strict=True)}
    projected = base + x @ (delta / norms)
    if not np.allclose(simulate(i, values), projected, atol=1e-8, rtol=1e-9):
        raise ArithmeticError("affine prediction failed verification")
    return {
        "rate": math.exp(p[log_rate]),
        "time_constant": math.exp(-p[log_rate]),
        "time_constant_bounds": [dt, span],
        "parameters": values,
        "profiled_relative_rmse": wave,
        "rate_evaluations": evaluations,
        "single_event_simulations": calls,
        "gain_evaluations": iterations,
    }


def _trial(e, record, anchors, comparison, proposal):
    """Enforce the original training gates and retain every parent decision."""
    spec = proposal["spec"]
    support = fitting.analyze_support(e.contract, spec, e.train)
    pre = common_construction.preflight(e.contract, spec, e.train)
    if pre["reasons"] or support["missing_inputs"] or support["missing"]:
        return {
            "status": "declined",
            "reason": "child preflight failed",
            "preflight": pre,
        }
    structural = fitting._diagnose(e.contract, spec, e.train)
    child = fitting._Engine(e.contract, spec, e.train, support, 100)
    child.set_resolution(e.substeps)
    search = _fit_local(child, proposal, comparison, anchors)
    receipt = child.replay({"parameters": search["parameters"]})
    if receipt is None:
        return {
            "status": "declined",
            "reason": "child failed independent replay",
            "search": search,
        }
    fit, replay = receipt
    report = fitting._describe(child, fit, replay)
    lost = [fit_protection.violations(a, report) for a in anchors]
    pairs = [
        p
        for p in report["contrasts"]["pairs"]
        if all(p[k] == comparison[k] for k in ("on", "off", "driver"))
    ]
    unchanged = all(
        old == new
        for old, new in zip(record, replay["curves"], strict=True)
        if old["trajectory_id"] != comparison["on"]
    )
    passed = (
        not any(lost)
        and unchanged
        and not report["reasons"]
        and len(pairs) == len(e.names)
        and all(p["adequate"] for p in pairs)
    )
    return {
        "status": "review_child" if passed else "declined",
        "proposal": proposal,
        "structural_error": structural,
        "search": search,
        "report": report,
        "curves": replay["curves"],
        "comparisons": pairs,
        "lost": lost,
        "unchanged_other_events": unchanged,
        "parent_nmse": anchors[0]["nmse"],
    }


def replay(e, fit: dict):
    """Bind a reference fit to this exact graph, fold and double-grid replay."""
    if set(fit["parameters"]) != set(e.keys):
        raise ValueError("Changed parameter names")
    result = e.replay({"parameters": fit["parameters"]})
    if result is None or result[0] != fit:
        raise ValueError("Parent fit differs on replay")
    return fitting._describe(e, *result), result[1]["curves"]


def run(
    contract: dict,
    spec: dict,
    train: list,
    fit: dict,
    *,
    protections: tuple[dict, ...] = (),
) -> dict:
    """Try one proof-directed edit. The original candidate is never overwritten."""
    support = fitting.analyze_support(contract, spec, train)
    e = fitting._Engine(contract, spec, train, support, 100)
    e.set_resolution(fit["rk4_substeps"])
    parent, curves = replay(e, fit)
    anchors = [parent, *[replay(e, f)[0] for f in protections]]
    audit = decay_conflict.assess(contract, spec, train, parent)
    output = {
        "training_only": True,
        "promoted": False,
        "diagnostic": audit,
        "status": "no_exclusion",
        "references": [a["fit"] for a in anchors],
    }
    if audit["action"] == "review_control":
        return output | {"status": "review_control"}
    if audit["action"] != "review_shared_rates":
        return output
    comparison = next(c for c in audit["comparisons"] if c["status"] == "excluded")
    output.update(status="review_equations", conflict=comparison)
    driver = comparison["driver"]
    active = [r.trajectory_id for r in e.rows if any(r.inputs[driver])]
    if active != [comparison["on"]]:
        return output | {"reason": "no isolated response to split"}
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            proposal = decay_revision.propose(
                contract,
                spec,
                target=comparison["target"],
                memory=comparison["memory"],
                driver=driver,
                parameters=fit["parameters"],
                rate=1 / comparison["step"],
            )
            if proposal is None:
                return output | {"reason": "no supported affine edit"}
            return output | _trial(e, curves, anchors, comparison, proposal)
    except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
        return output | {"status": "declined", "reason": str(exc)[:200]}


def summary(result: dict) -> dict:
    """Attach an independently checkable review to the archived parent."""
    pair = result.get("conflict", {})
    if result["promoted"] or result["training_only"] is not True:
        raise ValueError("Only training review records are permitted")
    return {
        "result_sha256": content_hash(result),
        "status": result["status"],
        "promoted": False,
        "reason": result.get("reason"),
        "recognized_targets": [b["target"] for b in result["diagnostic"]["blocks"]],
        "target": pair.get("target"),
        "driver": pair.get("driver"),
        "waveform_floor": pair.get("waveform_floor"),
        "event_nmse_cap": pair.get("event_nmse_cap"),
        "time_constant": result.get("search", {}).get("time_constant"),
        "nmse": result.get("report", {}).get("nmse"),
        "parent_nmse": result.get("parent_nmse"),
        "unchanged_other_events": result.get("unchanged_other_events"),
        "relative_errors": {
            p["target"]: {
                "waveform": p["rmse"] / p["rms"],
                "peak": abs(p["predicted"] / p["observed"] - 1),
            }
            for p in result.get("comparisons", [])
        },
    }
