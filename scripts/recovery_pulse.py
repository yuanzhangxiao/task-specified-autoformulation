"""Test superposition on proportional training pulses and fit nested responses."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from math import log

import numpy as np
from scipy.optimize import minimize

from autoformalism.research import fit_protection, trajectory_function_fitting
from autoformalism.research.input_contrast_revision import POLICY
from autoformalism.research.public_freeze_policy import _ancestors
from scripts import conditional_coefficients
from scripts.profile_recovery import Profile


def groups(e, report):
    """Match a common zero-input reference and at least three distinct heights."""
    rows = {r.trajectory_id: r for r in e.rows}
    pooled = defaultdict(dict)
    for pair in report["contrasts"]["pairs"]:
        u, y = pair["driver"], pair["target"]
        if u not in e.contract["external_inputs"] or pair.get("changed_auxiliaries"):
            continue
        on, off = rows[pair["on"]], rows[pair["off"]]
        x = np.asarray(on.inputs[u])
        if np.any(off.inputs[u]) or x.min() < 0 or x.max() <= 0:
            continue
        shape = tuple(np.round(x / x.max(), 10))
        pooled[u, pair["off"], shape][float(x.max())] = on.trajectory_id
    for (u, control, shape), events in sorted(pooled.items()):
        if len(events) < 3:
            continue
        off = rows[control]
        ids = [events[a] for a in sorted(events)]
        amplitude = np.array(sorted(events))[:, None]
        findings = {}
        for y in e.names:
            if (
                e.graph["variable_types"][y] != "differential"
                or u not in _ancestors(y, e.graph["sources"])[1]
            ):
                continue
            diff = np.array(
                [np.subtract(rows[k].targets[y], off.targets[y]) for k in ids]
            )
            proj = amplitude @ np.linalg.lstsq(amplitude, diff, rcond=None)[0]
            scale = e.scales[y]
            floor = float(np.mean(((diff[:, 1:] - proj[:, 1:]) / scale) ** 2))
            peaks = np.argmax(abs(diff), axis=1)
            if floor > 1e-4:
                findings[y] = {
                    "floor": floor,
                    "peaks": [float(off.time[j]) for j in peaks],
                }
        if findings:
            onset = off.time[int(np.argmax(np.array(shape) > 0))]
            delay = np.median(
                [v - onset for f in findings.values() for v in f["peaks"]]
            )
            tau = max(float(np.max(np.diff(off.time))), float(delay) / 3)
            area = float(np.dot(np.diff(off.time), shape[:-1]))
            if area > 0:
                yield {
                    "driver": u,
                    "off": control,
                    "on": ids,
                    "targets": findings,
                    "tau": tau,
                    "unit": max(events) * min(1.0, area / tau),
                }


def extend(spec, anchor, group, degree):
    """Feed bounded-duration forcing through a shared chain of relaxation states."""
    child = deepcopy(spec)
    g, f = child["graph"], child["formula"]
    p = f["parameters"] = dict(anchor)
    prefix = "pulse"
    used = (
        set(p)
        | set(g["variable_types"])
        | {u for src in g["sources"].values() for u in src}
    )
    while any(k.startswith(prefix) for k in used):
        prefix += "Z"
    rate = prefix + "Rate"
    p[rate] = -log(group["tau"])
    driver = group["driver"]
    previous = driver
    gains = []
    for i in range(1, 5):
        name = prefix + "Memory" + str(i)
        value = previous if i > 1 else f"({driver}/({group['unit']}))"
        g["variable_types"][name] = "differential"
        g["sources"][name] = sorted([name, previous])
        g["initializers"][name] = {"mode": "value", "scope": "shared_training"}
        f["initializers"][name] = "0"
        f["equations"][name] = f"exp({rate})*({value}-{name})"
        previous = name
        if i == 1:
            continue
        for y in group["targets"]:
            g["sources"][y] = sorted([*g["sources"][y], name])
            for power in range(1, degree + 1):
                k = prefix + "Gain" + str(len(gains))
                p[k] = 0.0
                gains.append(k)
                term = name if power == 1 else f"({name}**{power})"
                f["equations"][y] = f"({f['equations'][y]})+{k}*{term}"
    child["formula"] = trajectory_function_fitting.validate_formula(g, f)
    child["evidence"]["pulse_basis"] = {
        "group": group,
        "degree": degree,
        "gains": gains,
    }
    return child


def _stress(profile, group, transform):
    """Probe synthetic amplitudes using only initial readings and training forcing."""
    e = profile.e
    driver = group["driver"]
    largest = next(r for r in e.rows if r.trajectory_id == group["on"][-1])
    if np.asarray(largest.inputs[driver])[0] != 0 or e.spec["evidence"].get("offsets"):
        raise ArithmeticError(
            "Stress requires a pulse after initialization and unshifted outputs"
        )
    records = []
    for multiplier in (1.25, 1.5, 1.75, 2.0):
        row = deepcopy(largest)
        row.inputs[driver] = np.asarray(row.inputs[driver]) * multiplier
        records.append(e.model.record(row))

    # Beyond observed amplitudes, a lower observed level has no status as
    # a hard bound. Compare it with a small interior domain reserve.
    reserve = 0.9 * np.maximum(0, e.obs.min(axis=1, keepdims=True))
    if group["stress"] == "domain":
        reserve = np.minimum(reserve, 0.02 * profile.scale)

    def simulate(x):
        profile.calls += 1
        result = np.concatenate([y for y, _ in e.model.run(records, x)], axis=1)
        return ((result - reserve) / profile.scale).ravel()

    initial = e.vector(e.spec["formula"]["parameters"])
    values = simulate(initial)
    columns = []
    for j in profile.ids:
        p = initial.copy()
        p[j] += 1
        columns.append(simulate(p) - values)
    return np.column_stack(columns) @ transform, -values, simulate


def fit(e, ref, index):
    """Fix the parent and pulse rates. Optimize new gains under event caps."""
    profile = Profile(e, require_affine=False)
    names = e.spec["evidence"]["pulse_basis"]["gains"]
    if set(names) != set(conditional_coefficients.choose(e.spec, names)) or not set(
        names
    ) <= set(profile.active):
        raise ArithmeticError("Pulse correction has no joint affine certificate")
    profile.ids = [e.keys.index(k) for k in names]
    anchor = e.spec["formula"]["parameters"]
    design = profile.design(anchor)
    matrix = profile.matrix(design)
    _, s, v = np.linalg.svd(matrix[:, 1:], full_matrices=False)
    if s[-1] <= 1e-10 * s[0]:
        raise ArithmeticError("Pulse basis unresolved")
    ridge = 1e-3 * s[0]
    transform = v.T / np.hypot(s, ridge)
    d = design[..., 1:] @ transform
    initial = design[..., 0]
    target = -(matrix[:, 1:] @ transform).T @ matrix[:, 0]
    caps = fit_protection.search_caps(e, ref)
    # Scale the ellipsoids to comparable constraint tolerances.
    grams = []
    for j in range(len(e.names)):
        for region in profile.slices:
            block = slice(region.start + 1, region.stop)
            a = np.c_[initial[j, block], d[j, block]]
            grams.append(a.T @ a / len(a))
    limits = list(caps[: len(grams)])
    extra = []
    # Express response protections on exactly the same post-onset windows as replay.
    for pair in ref["contrasts"]["pairs"]:
        if not pair["informative"] or not (pair["sign_ok"] or pair["adequate"]):
            continue
        ((j, on, off, k, rms, amp),) = fit_protection.windows(
            e, {"target": pair["target"], "pairs": [pair]}
        )
        err = np.c_[initial[j, on] - initial[j, off], d[j, on] - d[j, off]]
        if pair["adequate"]:
            grams.extend([err.T @ err / len(err), np.outer(err[k], err[k])])
            limits.extend(
                [
                    (1 - 1e-5) * (POLICY["max_relative_rmse"] * rms) ** 2,
                    (1 - 1e-5) * (POLICY["max_relative_peak_error"] * amp) ** 2,
                ]
            )
        elif pair["sign_ok"]:
            extra.append(err[k] / (pair["observed"] / e.scale[j]))
    gram = np.asarray(grams)
    limits = np.asarray(limits)
    scale = np.maximum(limits, 1e-6)

    def slack(x):
        p = np.r_[1.0, x]
        return (limits - (gram @ p) @ p) / scale

    def jac(x):
        return -2 * (gram @ np.r_[1.0, x])[:, 1:] / scale[:, None]

    # Preserve the low-level margin from the preceding projection.
    for j, name in enumerate(e.names):
        if not e.spec["evidence"].get("offsets", {}).get(name):
            floor = 0.9 * max(0.0, float(np.min(e.obs[j])))
            profile.floor[j] = np.maximum(profile.floor[j], floor)
    low = ((profile.floor - e.obs) / profile.scale - initial).ravel()
    slopes = d.reshape(-1, len(s))
    group = e.spec["evidence"]["pulse_basis"]["group"]
    simulate = None
    if group.get("stress"):
        g, minimum, simulate = _stress(profile, group, transform)
        slopes = np.vstack([slopes, g])
        low = np.r_[low, minimum]
    if extra:
        signs = np.asarray(extra)
        slopes = np.vstack([slopes, signs[:, 1:]])
        low = np.r_[low, -1 + 1e-6 - signs[:, 0]]
    start = (
        np.zeros(len(s)) if not index else target / 2 + 1e-3 * np.cos(np.arange(len(s)))
    )
    x = start
    cuts = np.array([], dtype=int)
    calls = 0
    for _ in range(20):
        cons = [{"type": "ineq", "fun": slack, "jac": jac}]
        if len(cuts):
            cons.append(
                {
                    "type": "ineq",
                    "fun": lambda z, c=cuts: slopes[c] @ z - low[c],
                    "jac": lambda z, c=cuts: slopes[c],
                }
            )
        res = minimize(
            lambda z: ((z - target) @ (z - target), 2 * (z - target)),
            x,
            jac=True,
            method="SLSQP",
            constraints=cons,
            options={"ftol": 1e-11, "maxiter": 400},
        )
        calls += res.nfev
        if not res.success:
            raise ArithmeticError(res.message)
        x = res.x
        gap = low - slopes @ x
        if max(gap) <= 1e-8:
            break
        cuts = np.union1d(cuts, np.argsort(-gap, kind="stable")[:10])
    else:
        raise ArithmeticError("Pulse domain cuts exhausted")

    def vector(z):
        p = e.vector(anchor)
        p[profile.ids] += transform @ z
        return p

    def parameters(z):
        return dict(zip(e.keys, vector(z).tolist(), strict=True))

    if not np.allclose(profile.error(vector(x)), initial + d @ x, rtol=1e-7, atol=2e-8):
        raise ArithmeticError("Pulse basis mismatch")
    if simulate is not None and min(simulate(vector(x))) < -1e-7:
        raise ArithmeticError("Synthetic domain margin failed direct replay")
    return {
        "initial": parameters(start),
        "parameters": parameters(x),
        "calls": profile.calls,
        "objective": float(matrix[:, 0] @ matrix[:, 0] + x @ x - 2 * x @ target),
        "evaluations": int(calls),
        "success": True,
        "conditional_on": sorted(set(e.keys) - set(names)),
    }
