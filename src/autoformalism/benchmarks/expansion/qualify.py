"""Training-only qualification of one system and law.

This module never imports a held-out schedule. Everything it reports can be rebuilt
from the 16 training events alone. Diagnostics that need validation, test or
challenge events are private and live in :mod:`diagnostics`.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import multivariate_normal

from autoformalism.benchmarks.expansion.events import (
    KNOTS,
    Event,
    comparison,
    event_knots,
    training,
)
from autoformalism.benchmarks.expansion.observe import STRIDES, mask
from autoformalism.benchmarks.expansion.release import training_sd
from autoformalism.benchmarks.expansion.simulate import (
    CHECK,
    Run,
    initial_state,
    integrate,
    solve,
)
from autoformalism.benchmarks.expansion.systems import System
from autoformalism.benchmarks.expansion.text import clause_audit

ALPHA = 0.025
PERCENTS = (1, 5, 10)
WEAK_SD = 0.1  # two measurement SDs at the 5% level


def _order_power(time, lower, higher, sigma, stride):
    from scripts import benchmark_order_power as order  # shared design calculation

    return order.anticipate(
        time, lower, higher, sigma=sigma, alpha=ALPHA, stride=stride
    ).probability_of_rejection


def operating_point(system: System, law: str) -> dict:
    if not system.equilibrium_preparation:
        return {
            "kind": "transient",
            "note": "common normalized seed; no equilibrium operating point",
        }
    u = np.asarray(system.nominal, float)
    x = system.preparation(law)
    residual = float(np.abs(system.rhs(x[:, None], u[:, None], law)).max())
    eig = np.linalg.eigvals(system.jacobian(x, u, law))
    return {
        "kind": "focus" if np.any(np.abs(eig.imag) > 1e-9) else "node",
        "residual": residual,
        "eigenvalues": [[float(v.real), float(v.imag)] for v in eig],
        "max_real": float(eig.real.max()),
    }


def _input_levels(system: System) -> tuple[list[np.ndarray], str]:
    if system.key == "chemotaxis":
        levels = (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)
        return [np.array([v]) for v in levels], "attractant 0-2000 uM"
    axes = [
        np.linspace(n - 1.5 * d, n + 1.5 * d, 7 if len(system.inputs) == 2 else 13)
        for n, d in zip(system.nominal, system.delta, strict=True)
    ]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    return list(grid.reshape(-1, len(axes))), "nominal +- 1.5 amplitude units"


def input_range(system: System, law: str) -> dict:
    """Roots found and locally stable over a range wider than any commanded level."""
    if not system.equilibrium_preparation:
        return {
            "applicable": False,
            "note": "transient experiment; stability over a drive range does not apply",
        }
    grid, span = _input_levels(system)
    worst, failures, residual, oscillatory = -np.inf, 0, 0.0, 0
    for u in grid:
        x = system.equilibrium(u, law)
        if x is None:
            failures += 1
            continue
        error = np.abs(system.rhs(x[:, None], u[:, None], law)).max()
        residual = max(residual, float(error))
        eig = np.linalg.eigvals(system.jacobian(x, u, law))
        worst = max(worst, float(eig.real.max()))
        oscillatory += int(np.any(np.abs(eig.imag) > 1e-9))
    return {
        "applicable": True,
        "span": span,
        "levels": len(grid),
        "root_failures": failures,
        "max_residual": residual,
        "max_real_eigenvalue": worst,
        "levels_with_complex_eigenvalues": oscillatory,
        "local_stability_only": True,
    }


# ------------------------------------------------------------- observed-only checks
def _reversal(system: System, run: Run, sd: dict) -> dict:
    key = system.hard[0]
    a = run.output(key, "train_initial_output_a")
    b = run.output(key, "train_initial_output_b")
    gap = a - b
    i = int(np.argmin(gap))
    return {
        "check": "order reversal under common constant forcing",
        "class_excluded": (
            "the measured output is the only state of a unique ODE; identical forcing, "
            "shared parameters, common hidden preparation"
        ),
        "initial_gap": float(gap[0]),
        "minimum_gap": float(gap[i]),
        "time_of_minimum": float(run.time[i]),
        "reversed": bool(gap[i] < -1e-9 * max(1.0, abs(gap[0]))),
        "power": {
            f"{pct}%_stride{st}": _order_power(run.time, b, a, sd[key] * pct / 100, st)
            for st in STRIDES
            for pct in PERCENTS
        },
        "power_kind": "prospective, Bonferroni over all readings",
    }


def _monotone(system: System, run: Run, sd: dict) -> dict:
    key = system.hard[0]
    z = run.output(key, "train_zero")
    p = int(np.argmax(z))
    c, rho = float(ndtri(1 - ALPHA)), 1 / np.sqrt(2)
    power = {}
    for stride in STRIDES:
        kept = np.flatnonzero(mask(KNOTS, stride))
        q = int(kept[np.argmin(np.abs(kept - p))])
        for pct in PERCENTS:
            s = sd[key] * pct / 100
            upper = [float(z[q] - z[0]) / s - c, float(z[q] - z[-1]) / s / 2**0.5 - c]
            law = multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]])
            power[f"{pct}%_stride{stride}"] = float(law.cdf(upper))
    return {
        "check": "monotonicity under constant input",
        "class_excluded": (
            "the measured output is the only state of a time-invariant ODE; under a "
            "constant input such a state cannot rise and then fall"
        ),
        "rise": float(z[p] - z[0]),
        "fall": float(z[p] - z[-1]),
        "peak_time": float(run.time[p]),
        "power": power,
        "power_kind": "prospective, both comparisons must reject",
    }


def _fixed_inequalities(margins: list[float]) -> dict:
    """Power when every listed margin, in training SDs, must be significant."""
    z = float(ndtri(1 - ALPHA))
    return {
        f"{pct}%": float(np.prod(ndtr(np.asarray(margins) * 100 / pct / 2**0.5 - z)))
        for pct in PERCENTS
    }


def _competitive_order(system: System, run: Run, sd: dict) -> dict:
    """Two inhibitory percepts alone cannot reverse order after a common return."""
    start, later = 360, 392  # return of the pulse; both knots survive every stride
    diff = {
        k: (run.output(k, "train_left_pulse_p1") - run.output(k, "train_zero")) / sd[k]
        for k in system.hard
    }
    left, right = (diff[k] for k in system.hard)
    margins = [left[start], -right[start], -left[later]]
    return {
        "check": "conditional order reversal of two percepts",
        "class_excluded": (
            "the two measured percepts are the only states of a unique ODE and each "
            "cross-effect is nonpositive throughout the domain; identical forcing "
            "after the pulse returns"
        ),
        "not_excluded": (
            "another observation map, an additional state, a cross-effect that changes "
            "sign, or event-dependent forcing. No adaptation state is identified"
        ),
        "difference_at_return_sd": [float(left[start]), float(right[start])],
        "difference_later_sd": [float(left[later]), float(right[later])],
        "times": [float(run.time[start]), float(run.time[later])],
        "reversed": bool(min(margins) > 0),
        "power": _fixed_inequalities(margins),
        "power_kind": (
            "illustrative: three fixed inequalities chosen on the clean design, for a "
            "future prespecified check"
        ),
    }


def _monotone_input(system: System, run: Run, sd: dict) -> dict:
    """Activity alone cannot rise above a run that never saw more attractant."""
    key, knot = system.hard[0], 364  # 4 s after removal; survives every stride
    e, zero = "train_adapt_then_remove_100", "train_zero"
    more = run.inputs[0, run.column(e)] - run.inputs[0, run.column(zero)]
    diff = (run.output(key, e) - run.output(key, zero)) / sd[key]
    return {
        "check": "conditional overshoot after removal",
        "class_excluded": (
            "activity is the only state, or an instantaneous function, and more "
            "attractant never raises it"
        ),
        "not_excluded": (
            "an additional state, a readout of a hidden state, or an attractant effect "
            "that changes sign. No methylation state is identified"
        ),
        "attractant_never_below_control": bool(np.all(more >= 0)),
        "difference_later_sd": [float(diff[knot])],
        "largest_overshoot_sd": float(diff.max()),
        "times": [float(run.time[knot])],
        "reversed": bool(diff[knot] > 0 and np.all(more >= 0)),
        "power": _fixed_inequalities([float(diff[knot])]),
        "power_kind": (
            "illustrative: one fixed inequality chosen on the clean design, for a "
            "future prespecified check"
        ),
    }


def observed_only(system: System, run: Run, sd: dict) -> dict:
    """Can the measured outputs alone explain the training data, under which premise?"""
    if system.key == "A7":
        return _competitive_order(system, run, sd)
    if system.key == "A8":
        return _monotone(system, run, sd)
    if system.key == "chemotaxis":
        return _monotone_input(system, run, sd)
    return _reversal(system, run, sd)


# ------------------------------------------------------------- design of the inputs
def excitation(system: System, run: Run, rows: list[Event], sd: dict) -> dict:
    """Size of every contrast with its matched control, and what it can be read as."""
    lookup = {e.event_id: e for e in rows}
    out = []
    for e in rows:
        if not e.control:
            continue
        gaps = np.stack(
            [
                (run.output(k, e.event_id) - run.output(k, e.control)) / sd[k]
                for k in system.hard
            ]
        )
        found = comparison(system, e, lookup[e.control])
        until = found["single_input_until_knot"]
        out.append(
            {
                "event": e.event_id,
                "control": e.control,
                "contrast": found["contrast"],
                "changed_inputs": found["changed_inputs"],
                "single_input_until": None if until is None else float(run.time[until]),
                "peak_sd": float(np.abs(gaps).max()),
                "rms_sd": float(np.sqrt(np.mean(gaps**2))),
            }
        )
    peaks = [r["peak_sd"] for r in out]
    return {
        "events": out,
        "weak": [r["event"] for r in out if r["peak_sd"] < WEAK_SD],
        "smallest_peak_sd": min(peaks),
        "median_peak_sd": float(np.median(peaks)),
    }


def changed_effect(system: System, run: Run, canonical: Run) -> dict:
    """Law change on the training design, as a peak and over the whole event."""
    gaps = np.stack(
        [
            (run.outputs[k] - canonical.outputs[k]) / canonical.outputs[k].std()
            for k in system.hard
        ]
    )
    peak = np.abs(gaps).max(axis=(0, 2))
    rms = np.sqrt(np.mean(gaps**2, axis=(0, 2)))
    visible = int((rms > WEAK_SD).sum())
    return {
        "peak_sd": peak.tolist(),
        "rms_sd": rms.tolist(),
        "median_peak_sd": float(np.median(peak)),
        "median_rms_sd": float(np.median(rms)),
        "events_peak_above_0.1": int((peak > WEAK_SD).sum()),
        "events_rms_above_0.1": visible,
        "strength": (
            "localized" if visible == 0 else "partial" if visible < 8 else "broad"
        ),
        "scale": "clean canonical training SD",
    }


def _rk4(system: System, law: str, u: np.ndarray, x0, time, substeps: int):
    """Classical Runge-Kutta with equal steps inside every knot interval."""
    x, out = np.asarray(x0, float)[:, None], [np.asarray(x0, float)]
    for i, h in enumerate(np.diff(time)):
        left, right = u[:, i : i + 1], u[:, i + 1 : i + 2]
        d = h / substeps
        for j in range(substeps):
            a, m, b = (
                left + (right - left) * (j + f) / substeps for f in (0.0, 0.5, 1.0)
            )
            k1 = system.rhs(x, a, law)
            k2 = system.rhs(x + d / 2 * k1, m, law)
            k3 = system.rhs(x + d / 2 * k2, m, law)
            k4 = system.rhs(x + d * k3, b, law)
            x = x + d / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(x[:, 0])
    return np.array(out).T


def step_error(system: System, law: str, run: Run, rows: list[Event], sd) -> dict:
    """Worst training error of fixed-step RK4, for methods that integrate that way."""
    worst = {}
    for substeps in (1, 4, 16):
        gap = 0.0
        for j, e in enumerate(rows):
            u = run.inputs[:, j]
            with np.errstate(all="ignore"):
                x = _rk4(
                    system, law, u, initial_state(system, law, e), run.time, substeps
                )
                y = system.output_values(x, u)
            for k in system.hard:
                d = np.abs(y[k] - run.outputs[k][j]).max() / sd[k]
                gap = max(gap, float(d) if np.isfinite(d) else np.inf)
        worst[f"{substeps}_steps_per_sample"] = gap if np.isfinite(gap) else None
    return worst


def coarse_forcing(system: System, law: str, run: Run, rows: list[Event], sd) -> dict:
    """What an adapter would change if it dropped input knots with the targets."""
    out = {}
    for stride in STRIDES[1:]:
        gap, keep = 0.0, np.flatnonzero(mask(KNOTS, stride))
        for j, e in enumerate(rows):
            u = event_knots(system, e)[:, keep]
            x = solve(system, law, run.time[keep], u, initial_state(system, law, e))
            y = system.output_values(x, u)
            for k in system.hard:
                d = np.abs(y[k] - run.outputs[k][j][keep]).max() / sd[k]
                gap = max(gap, float(d))
        out[f"stride_{stride}_max_error_sd"] = gap
    return out


ASSESSMENT_NOTES = {
    "A7": (
        "two measured outputs: declare one output per query; the other percept is "
        "measured, not supplied"
    ),
    "A8": (
        "common seed rather than an equilibrium; responses depend on onset, so matched "
        "pairs share onset times"
    ),
    "chemotaxis": (
        "activity is algebraic in the attractant, so a held step changes it instantly; "
        "declare a right-continuous readout at step times"
    ),
}


def assessment(system: System) -> dict:
    """Eligibility for the separate statistical track. No verdict is implied."""
    return {
        "scalar_output_query": "yes" if len(system.hard) == 1 else "per output",
        "common_exact_preparation": "yes",
        "known_positive_sd": "declarable; instrument declaration pending",
        "exact_held_inputs": (
            "needs a separate held-input panel; forecast files use linear "
            "interpolation and must not be relabelled"
        ),
        "status": (
            "eligible only through a separately generated held-input panel A/B; not "
            "eligible from forecast files"
        ),
        "note": ASSESSMENT_NOTES.get(system.key, ""),
        "paired_design_and_power": (
            "pending: panel B schedules, effect size and power not yet built"
        ),
    }


def training_report(system: System, law: str) -> dict:
    """Complete record behind one row of the qualification sheet."""
    rows = training(system)
    run = integrate(system, law, rows)
    check = integrate(system, law, rows, CHECK)
    sd = training_sd(system, run)
    gap = max(
        float(np.abs(run.outputs[k] - check.outputs[k]).max()) / sd[k] for k in sd
    )
    report = {
        "system": system.key,
        "law": law,
        "title": system.title,
        "field": system.field_name,
        "equation_family": system.family,
        "training_events": len(rows),
        "future_schedules_used": 0,
        "preparation": {
            q.key: float(v)
            for q, v in zip(system.states, system.preparation(law), strict=True)
        },
        "shift_unit": system.shift_unit(),
        "operating_point": operating_point(system, law),
        "input_range": input_range(system, law),
        "events_in_domain": int(system.valid(run.states).sum()),
        "solver_agreement_max_sd": gap,
        "fixed_step_rk4_max_error_sd": step_error(system, law, run, rows, sd),
        "coarse_forcing_adapter": coarse_forcing(system, law, run, rows, sd),
        "training_sd": sd,
        "noise_sd": {
            f"{p}%": {k: v * p / 100 for k, v in sd.items()} for p in PERCENTS
        },
        "excitation": excitation(system, run, rows, sd),
        "observed_only_control": observed_only(system, run, sd),
        "clause_audit": clause_audit(system),
        "assessment": assessment(system),
    }
    if law == "changed":
        report["changed_effect"] = changed_effect(
            system, run, integrate(system, "canonical", rows)
        )
    return report
