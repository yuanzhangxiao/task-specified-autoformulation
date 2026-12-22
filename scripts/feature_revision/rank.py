"""Map timing and shape deficits through a coupled sensitivity calculation.

A linearization proposes fits. Admission always recomputes the original tests.
Column zero is the observed minus predicted trajectory, followed by tunable
coordinates and candidate directions. No future observations drive the ODE.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations_with_replacement

import numpy as np

from autoformalism.research.integrated_forecast import inputs
from scripts import orion_feature_fit
from scripts.coupled_revision import influence, numeric, operators, placement
from scripts.protected_rehearsal import nominate, policy, shapes, wiring

from . import features


def _moments(study, group, columns, predicted):
    """Use the solver's local loss and average it within each event first."""
    col = group["output"]
    keys = defaultdict(list)
    for item in group["focus"]:
        keys[item["row"]].append(item["key"])
    offsets = np.cumsum([0, *[len(x["time"]) for x in study.rows]])
    blocks = []
    for i, names in keys.items():
        t = np.asarray(study.rows[i]["time"])
        y = study.observations[i][:, col]
        start, stop = offsets[i : i + 2]
        matrix = columns[start:stop, col].copy()
        matrix[:, 0] = predicted[start:stop, col]
        sd = study.sd[col]
        tests = shapes.trace(t, y, matrix[:, 0], sd)
        for key in names:
            v = np.stack(orion_feature_fit._errors(t, y, matrix, sd, tests, key))
            # _errors returns prediction minus observation. Fit the opposite
            # displacement with the actual prediction derivatives.
            v[:, 0] *= -1
            blocks.append(v / np.sqrt(len(v) * len(names) * len(keys)))
    return np.vstack(blocks)


def _terms(study, model, curve, rejected):
    """Only simple bounded main effects and products of declared signals."""
    if len(model["terms"]) >= 2:
        return
    law = study.team.law
    axes = placement._axes(law, curve)
    for j, site in enumerate(law.ports):
        indices = [i for i in axes if law.levels[i] in site.sources]
        for a, b in combinations_with_replacement(indices, 2):
            choices = ("A*X", "A*X**2") if a == b else ("A*X*Y",)
            for template in choices:
                term = {
                    "port": j,
                    "operation": "T",
                    "settings": [1.0],
                    "axes": [axes[a], axes[b]],
                    "template": template,
                }
                if any(all(t[k] == v for k, v in term.items()) for t in model["terms"]):
                    rejected["duplicate"] += 1
                    continue
                x, y = placement.coords(curve.levels, term["axes"]).T
                yield j, {"term": term}, operators.numerical(term, x, y)


def _routes(study, proof, grid, rejected):
    """Screen direct and filtered public-input influences on every reachable output."""
    team, rows = study.team, study.rows
    law = team.law
    requests = [inputs(r) for r in rows]
    step = max(float(s.dt.max()) for s in law.schedules) / grid["fit"]
    duration = float(np.median([s.dt.sum() for s in law.schedules]))
    taus = np.geomspace(2 * step, max(4 * step, duration), 6)
    for driver in rows[0]["inputs"]:
        try:
            origin = wiring.origin(team, driver)
        except ValueError as exc:
            rejected[str(exc)] += 1
            continue
        signals = [np.asarray(q["inputs"][driver], float) - origin for q in requests]
        scale = float(np.max(abs(np.concatenate(signals))))
        if not scale or np.ptp(np.concatenate(signals)) == 0:
            rejected["no_variation"] += 1
            continue
        direct = np.concatenate(signals) / scale
        filtered = np.vstack(
            [
                nominate.filtered(taus, s.dt, x / scale)
                for s, x in zip(law.schedules, signals, strict=True)
            ]
        )
        for j in range(len(law.ports)):
            for kind in ("direct", "lag"):
                route = {
                    "kind": kind,
                    "port": j,
                    "driver": driver,
                    "origin": origin,
                    "scale": scale,
                }
                allowed = []
                for k, target in enumerate(law.targets):
                    try:
                        wiring.admissible(team, study.record, proof, route, target)
                    except ValueError as exc:
                        rejected[str(exc)] += 1
                    else:
                        allowed.append(k)
                if not allowed:
                    continue
                meta = {"route": route, "outputs": allowed}
                if kind == "direct":
                    yield j, meta, direct
                else:
                    for i, tau in enumerate(taus):
                        yield (
                            j,
                            meta | {"tau": float(tau), "step": step},
                            filtered[:, i],
                        )


def _directions(study, proof, grid, start, law, curve, rejected):
    """Propagate additions through all downstream states at the incumbent."""
    if policy.cost(start)[2] >= 3:
        return [], [], 0
    by_site = defaultdict(list)
    for j, item, value in _terms(study, start["model"], curve, rejected):
        by_site[j].append((item, value))
    if not start.get("route"):
        for j, item, value in _routes(study, proof, grid, rejected):
            by_site[j].append((item, value))
    if not by_site:
        return [], [], 0
    trace = influence.trace(law, grid["fit"], curve)
    specs, columns = [], []
    for j, probes in by_site.items():
        values = np.column_stack([v for _, v in probes])
        delta = trace.propagate(j, values)
        for k, (item, _) in enumerate(probes):
            if not np.isfinite(delta[:, :, k]).all():
                rejected["nonfinite"] += 1
                continue
            specs.append(item)
            columns.append(delta[:, :, k : k + 1])
    return specs, columns, trace.differences


def _offer(spec, gain, score):
    radius = 3 * abs(gain)
    if not 1e-14 < radius <= 1e8:
        return None
    proposal = {"score": float(score), "linear_gain": float(gain)}
    if "term" in spec:
        return proposal | {"term": spec["term"] | {"radius": float(radius)}}
    steps, start = [float(radius)], [0.0]
    if "tau" in spec:
        steps.append(float(min(np.log(4.0), np.log(spec["tau"] / spec["step"]))))
        start.append(float(np.log(spec["tau"])))
    return proposal | {"route": spec["route"], "radii": steps, "start": start}


def _rank(gram, coords, specs, output):
    """Pivot on affordable refit gains. Residualize offers against that span."""
    g = gram.copy()
    if not np.isfinite(g).all():
        raise ArithmeticError("Nonfinite feature design")
    order = []
    n = len(coords) + 1
    available = list(range(1, n))
    energy = np.diag(g).copy()
    while available and len(order) < placement.BLOCK + 1:
        live = [i for i in available if g[i, i] > max(1e-24, 1e-10 * energy[i])]
        if not live:
            break

        def gain(i, matrix=g):
            x = np.clip(matrix[i, 0] / matrix[i, i], -1, 1)
            return round(float(x * (2 * matrix[i, 0] - matrix[i, i] * x)), 12)

        j = max(live, key=gain)
        order.append(coords[j - 1])
        available.remove(j)
        g -= np.outer(g[j], g[j]) / g[j, j]
    top = {}
    for j, spec in enumerate(specs, n):
        kind = "term" if "term" in spec else "route"
        if "outputs" in spec and output not in spec["outputs"]:
            continue
        if g[j, j] <= max(1e-24, 1e-10 * energy[j]):
            continue
        step = g[0, j] / g[j, j]
        score = step * g[0, j] / max(g[0, 0], 1e-24)
        if not 1e-10 < score < 1.000001:
            continue
        offer = _offer(spec, step, score)
        if offer and (
            kind not in top or round(score, 12) > round(top[kind]["score"], 12)
        ):
            top[kind] = offer
    return {"coords": order, **top}


def screen(study, proof, grid, start):
    """Use one linearization for every group. Fall back to refits if it fails."""
    report = start["review"]["report"]
    groups = features.groups(report)
    costs = {"forward": 0, "jacobian": 0, "extra": 0, "differences": 0}
    rejected = Counter()
    if not groups:
        return {"groups": [], "cost": costs, "directions": 0, "excluded": {}}
    team, m = study.team, start["model"]
    radii = team.ranges(m)
    radii[len(team.law.point) :] = np.minimum(
        radii[len(team.law.point) :], 0.35 * np.abs(m["point"][len(team.law.point) :])
    )
    coords = np.flatnonzero(radii > 0).tolist()
    law = numeric.bundle(team, m)
    fall = {"groups": [q | {"coords": coords[: placement.BLOCK + 1]} for q in groups]}
    engine = None
    try:
        costs["forward"] = 1
        curve = numeric.Engine(law, grid["fit"])()
        columns = [(np.vstack(study.observations) - curve.y)[:, :, None]]
        if coords:
            engine = numeric.Engine(law, grid["fit"], coords, radii[coords])
            y, jac = engine()
            if not np.allclose(y, curve.y, rtol=1e-9, atol=1e-9):
                raise ArithmeticError("Jacobian and simulation disagree")
            columns.append(jac)
        specs, extras, costs["differences"] = _directions(
            study, proof, grid, start, law, curve, rejected
        )
        raw = np.concatenate([*columns, *extras], axis=2)
        w, _ = placement._layout(study.rows, law, study.sd, [])
        n = raw.shape[-1]
        base = (raw * w[:, :, None]).reshape(-1, n)
        global_loss = base.T @ base / len(study.rows)
        result = []
        for group in groups:
            local = _moments(study, group, raw, curve.y)
            gram = local.T @ local
            # A different route can move the predicted extremum, invalidating
            # its local derivative. Give the complete waveform equal initial
            # weight for placement. The constrained solver can then focus.
            gram += gram[0, 0] * global_loss / max(1e-12, global_loss[0, 0])
            result.append(group | _rank(gram, coords, specs, group["output"]))
    except (ArithmeticError, np.linalg.LinAlgError):
        return fall | {"cost": costs, "diagnostic": "screen_unresolved"}
    finally:
        if engine is not None:
            costs.update(
                jacobian=engine.calls,
                extra=engine.forward.calls if engine.forward else 0,
            )
    return {
        "groups": result,
        "directions": len(specs),
        "cost": costs,
        "excluded": dict(rejected),
    }
