"""Training-only qualification of one system and law; no forecast or fitted model.

Every quantity below is computed from clean reference simulations of the frozen
development manifest. Validation and test events are used only for the withheld
consequence and the excitation inventory, never for any fitted quantity.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtri
from scipy.stats import multivariate_normal

from autoformalism.benchmarks.expansion import consequences
from autoformalism.benchmarks.expansion.candidates import project_replay, tier_outputs
from autoformalism.benchmarks.expansion.events import KNOTS, events
from autoformalism.benchmarks.expansion.release import (
    formal_reading,
    public_split,
    training_sd,
)
from autoformalism.benchmarks.expansion.simulate import CHECK, integrate
from autoformalism.benchmarks.expansion.systems import System

ALPHA = 0.025
PERCENTS = (1, 5, 10)
STRIDES = (1, 2, 4)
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


def input_range(system: System, law: str) -> dict:
    """Roots found and stable over nominal +- 1.5 amplitude units (or attractants)."""
    if not system.equilibrium_preparation:
        return {
            "applicable": False,
            "note": "transient experiment; stability over a drive range does not apply",
        }
    if system.key == "chemotaxis":
        grid = [
            np.array([v]) for v in (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)
        ]
        span = "attractant 0-2000 uM (largest commanded level 1000 uM)"
    elif len(system.inputs) == 2:
        lv = [
            np.linspace(n - 1.5 * d, n + 1.5 * d, 7)
            for n, d in zip(system.nominal, system.delta, strict=True)
        ]
        grid = [np.array([a, b]) for a in lv[0] for b in lv[1]]
        span = "7 x 7 grid over nominal +- 1.5 amplitude units per input"
    else:
        n, d = system.nominal[0], system.delta[0]
        grid = [np.array([v]) for v in np.linspace(n - 1.5 * d, n + 1.5 * d, 13)]
        span = (
            "13 levels over nominal +- 1.5 amplitude units (largest commanded "
            "excursion "
            "1.2)"
        )
    worst, failures, residual, oscillatory = -np.inf, 0, 0.0, 0
    for u in grid:
        x = system.equilibrium(u, law)
        if x is None:
            failures += 1
            continue
        residual = max(
            residual, float(np.abs(system.rhs(x[:, None], u[:, None], law)).max())
        )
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


def observed_only(system: System, run, sd: dict) -> dict:
    """Can the measured output alone explain the training data? Premise checks."""
    if system.key == "A7":
        return {
            "check": "not applicable",
            "reason": (
                "two measured outputs; the scalar order-preservation argument does "
                "not apply, and a planar observed-only model is not excluded by an "
                "order argument"
            ),
        }
    if system.key == "chemotaxis":
        return {
            "check": "not applicable",
            "reason": (
                "activity is a strictly monotone function of the single hidden "
                "methylation level at fixed attractant, so runs under common forcing "
                "preserve order by construction. A scalar time-invariant activity "
                "model adapted at every level cannot respond to a step from the "
                "adapted state; testing exact return needs a tolerance, so no exact "
                "noisy test is declared"
            ),
        }
    key = system.hard[0]
    y = run.outputs[key]
    if system.key == "A8":
        z = y[run.column("train_zero")]
        p = int(np.argmax(z))
        rise, fall = float(z[p] - z[0]), float(z[p] - z[-1])
        powers = {}
        for stride in STRIDES:
            kept = np.arange(0, KNOTS, stride)
            q = int(kept[np.argmin(np.abs(kept - p))])
            d1, d2 = float(z[q] - z[0]), float(z[q] - z[-1])
            for pct in PERCENTS:
                s = sd[key] * pct / 100
                c = float(ndtri(1 - ALPHA))
                a, b = c - d1 / s, c - d2 / (np.sqrt(2) * s)
                rho = 1 / np.sqrt(2)
                prob = float(
                    multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf(
                        [-a, -b]
                    )
                )
                powers[f"{pct}%_stride{stride}"] = prob
        return {
            "check": "monotonicity under constant input",
            "premise": (
                "a scalar time-invariant model of the infectious fraction under "
                "constant contact is monotone in time; the uncontrolled event rises "
                "and then falls"
            ),
            "rise": rise,
            "fall": fall,
            "peak_time": float(run.time[p]),
            "test": (
                "reject monotone if the reading at the design peak exceeds the exact "
                "start by z(0.975) SD and exceeds the final reading by z(0.975) x "
                "sqrt(2) SD; size <= 0.025 under either monotone direction"
            ),
            "power": powers,
        }
    a, b = run.column("train_initial_output_a"), run.column("train_initial_output_b")
    gap = y[a] - y[b]
    i = int(np.argmin(gap))
    power = {
        f"{pct}%_stride{st}": _order_power(
            run.time, y[b], y[a], sd[key] * pct / 100, st
        )
        for st in STRIDES
        for pct in PERCENTS
    }
    return {
        "check": "order reversal under common constant forcing",
        "premise": (
            "scalar differential output, identical nominal forcing, shared hidden "
            "preparation, no auxiliaries; a reversal rejects a scalar model of the "
            "output alone"
        ),
        "initial_gap": float(gap[0]),
        "minimum_gap": float(gap[i]),
        "time_of_minimum": float(run.time[i]),
        "reversed": bool(gap[i] < -1e-9 * max(1.0, abs(gap[0]))),
        "power": power,
    }


def excitation(system: System, run, manifest, sd: dict) -> dict:
    rows, hidden = [], [q.key for q in system.states if q.key not in system.hard]
    train = [run.column(e.event_id) for e in manifest if e.split == "train"]
    hsd = {k: float(run.states[system.state_index[k], train].std()) for k in hidden}
    for j, e in enumerate(manifest):
        if not e.control:
            continue
        c = run.column(e.control)
        target = max(
            float(np.abs(run.outputs[k][j] - run.outputs[k][c]).max() / sd[k])
            for k in system.hard
        )
        inner = max(
            (
                float(
                    np.abs(
                        run.states[system.state_index[k], j]
                        - run.states[system.state_index[k], c]
                    ).max()
                    / hsd[k]
                )
                for k in hidden
                if hsd[k] > 0
            ),
            default=0.0,
        )
        rows.append(
            {
                "event": e.event_id,
                "split": e.split,
                "contrast": e.contrast,
                "target_sd_units": target,
                "hidden_sd_units": inner,
            }
        )
    values = [r["target_sd_units"] for r in rows]
    return {
        "events": rows,
        "weak": [r["event"] for r in rows if 1e-6 <= r["target_sd_units"] < WEAK_SD],
        "zero": [r["event"] for r in rows if r["target_sd_units"] < 1e-6],
        "median_target_sd_units": float(np.median(values)),
        "min_target_sd_units": float(min(values)),
    }


def changed_effect(system: System, run, canonical, manifest) -> dict:
    train = [canonical.column(e.event_id) for e in manifest if e.split == "train"]
    sd = {k: float(canonical.outputs[k][train].std()) for k in system.hard}
    d = [
        max(
            float(np.abs(run.outputs[k][j] - canonical.outputs[k][j]).max() / sd[k])
            for k in system.hard
        )
        for j in train
    ]
    return {
        "max_abs_difference_over_canonical_sd": d,
        "median": float(np.median(d)),
        "max": float(max(d)),
        "events_above_0.1_sd": int(sum(v > 0.1 for v in d)),
        "events_above_0.2_sd": int(sum(v > 0.2 for v in d)),
        "silent": bool(max(d) < 1e-6),
    }


def roundtrip(system: System, law: str, run, manifest) -> dict:
    """Export the training split, read it back, integrate the reference law."""
    out = {}
    tiers = [("hard", "named"), ("easy", "named")] + (
        [("hard", "anonymous")] if law == "canonical" else []
    )
    sd = training_sd(system, run, manifest)
    for tier, naming in tiers:
        split = public_split(system, run, manifest, "train", tier, naming)
        reloaded = type(split).model_validate_json(split.model_dump_json())
        result = project_replay(system, law, tier, naming, reloaded)
        worst = max(result["max_abs_difference"].values())
        rel = max(
            v / sd[k]
            for (k, v) in zip(
                tier_outputs(system, tier),
                result["max_abs_difference"].values(),
                strict=True,
            )
        )
        out[f"{tier}_{naming}"] = {
            **result,
            "max_abs": worst,
            "max_over_training_sd": rel,
        }
    return out


def assessment(system: System) -> dict:
    notes = {
        "A7": (
            "two measured outputs: declare one output per query; the other percept is "
            "measured, not supplied"
        ),
        "A8": (
            "common seed rather than an equilibrium; responses depend on onset, so "
            "matched pairs share onset times"
        ),
        "chemotaxis": (
            "activity is algebraic in the attractant, so a held step changes it "
            "instantly; declare a right-continuous readout at step times"
        ),
    }
    return {
        "scalar_output_query": "yes" if len(system.hard) == 1 else "per output",
        "common_exact_preparation": "yes",
        "known_positive_sd": (
            "declarable (1, 5 or 10% of clean training SD); instrument declaration "
            "pending"
        ),
        "exact_held_inputs": (
            "requires a separate held-input panel; the forecast files use linear "
            "interpolation "
            "and must not be relabelled"
        ),
        "independent_events": "yes",
        "status": (
            "eligible only through a separately generated held-input panel A/B; not "
            "eligible "
            "from forecast files"
        ),
        "note": notes.get(system.key, ""),
        "paired_design_and_power": (
            "pending: panel B schedules, effect size and power not yet built"
        ),
    }


def qualify(system: System, law: str, with_roundtrip: bool = True) -> dict:
    manifest = events(system)
    run = integrate(system, law, manifest)
    check = integrate(system, law, manifest, CHECK)
    canonical = run if law == "canonical" else integrate(system, "canonical", manifest)
    sd = training_sd(system, run, manifest)
    diff = {
        k: float(np.abs(run.outputs[k] - check.outputs[k]).max()) for k in system.easy
    }
    formal = {}
    for tier in ("hard", "easy"):
        for naming in ("named", "anonymous"):
            try:
                formal_reading(system, naming, tier)
                formal[f"{tier}_{naming}"] = "valid"
            except Exception as exc:  # report, never hide
                formal[f"{tier}_{naming}"] = f"rejected: {exc}"
    result = {
        "system": system.key,
        "law": law,
        "title": system.title,
        "field": system.field_name,
        "events": {
            s: sum(e.split == s for e in manifest)
            for s in ("train", "validation", "test", "control")
        },
        "preparation": {
            q.key: float(v)
            for q, v in zip(system.states, system.preparation(law), strict=True)
        },
        "shift_unit": system.shift_unit(),
        "operating_point": operating_point(system, law),
        "input_range": input_range(system, law),
        "domain_valid_events": int(system.valid(run.states).sum()),
        "domain_total_events": len(manifest),
        "solver_agreement": {
            "reference": "DOP853 restarted at every knot, rtol 1e-11, atol 1e-13",
            "check": "LSODA restarted at every knot, rtol 1e-11, atol 1e-13",
            "max_abs": diff,
            "max_over_training_sd": max(diff[k] / sd[k] for k in system.easy),
        },
        "training_sd": sd,
        "noise_sd": {
            f"{p}%": {k: sd[k] * p / 100 for k in system.easy} for p in PERCENTS
        },
        "excitation": excitation(system, run, manifest, sd),
        "observed_only_control": observed_only(system, run, sd),
        "withheld_consequence": consequences.evaluate(system, run, manifest),
        "formal_readings": formal,
        "masks": {
            "stride_2": {"retained": len(range(0, KNOTS, 2)), "start_and_end": True},
            "stride_4": {"retained": len(range(0, KNOTS, 4)), "start_and_end": True},
            "representation": (
                "pending: the public trajectory schema requires every target on the "
                "full "
                "clock"
            ),
        },
        "assessment": assessment(system),
    }
    if law == "changed":
        result["changed_effect"] = changed_effect(system, run, canonical, manifest)
    if with_roundtrip:
        result["export_roundtrip"] = roundtrip(system, law, run, manifest)
    return result
