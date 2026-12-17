"""Find isolated measured → memory → measured paths and test shared-gain repairs."""

from __future__ import annotations

import ast
from collections import Counter

import numpy as np

from autoformalism.research import fit_protection, gain_interval
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.construction_parameter_audit import (
    _affine,
    _expand,
    _ExpansionLimit,
    _names,
    _NonAffine,
)
from autoformalism.research.decay_structure import _signs
from autoformalism.research.feature_refit import _derivative
from autoformalism.research.freeze_contract import _witness
from autoformalism.research.indirect_route import _relaxation
from autoformalism.research.input_contrast_revision import POLICY
from autoformalism.research.structural_span import Family


def _factor(node: ast.expr, key: str) -> bool:
    """Accept only a single signed or absolute multiplier on a fixed branch."""
    match node:
        case (
            ast.Name(id=name)
            | ast.Call(func=ast.Name(id="abs"), args=[ast.Name(id=name)])
        ):
            return name == key
        case ast.UnaryOp(operand=x):
            return _factor(x, key)
        case ast.BinOp(left=x, op=ast.Mult() | ast.Div(), right=y):
            if key not in _names(y):
                return _factor(x, key)
            return (
                isinstance(node.op, ast.Mult)
                and key not in _names(x)
                and _factor(y, key)
            )
    return False


def _local(
    f: Family, edges: dict, memory: str, source: str, free: set[str]
) -> dict | None:
    """The terminal scalar equation must be affine in state and private gains.

    The lag, its optional readout and the receiver may have no other clients.
    Their rates stay fixed in the exclusion calculation. Other states can have
    arbitrary dynamics independent of every coordinate in the affine block.
    """

    def clients(x):
        return sorted(k for k, deps in edges.items() if x in deps and k != x)

    lag = _relaxation(f.equations[memory], source, memory)
    if not lag or len(clients(memory)) != 1:
        return None
    (client,) = clients(memory)
    out = client if client in f.algebraic else None
    receiver = client
    if out:
        if len(clients(out)) != 1 or out in f.targets:
            return None
        (receiver,) = clients(out)
    if (
        receiver == source
        or receiver not in f.targets
        or clients(receiver)
        or any(
            f.rules.get(k, {}).get("mode") != "observed_initial"
            or f.rules[k]["channel"] != k
            for k in (receiver, source)
        )
    ):
        return None
    params = set(f.parameters)
    counts = Counter(
        n.id
        for x in (*f.equations.values(), *f.initial.values())
        for n in ast.walk(x)
        if isinstance(n, ast.Name)
    )
    private = {n for n in free if counts[n] == 1}
    if lag["rate_parameter"] not in private:
        return None
    rhs = f.equations[receiver]
    full = _expand(rhs, {out: f.equations[out]}) if out else rhs
    terms = _affine(full, params)
    if (
        receiver not in terms
        or _signs(terms[receiver]) != {-1}
        or memory not in terms
        or counts[memory] != 2
        or (out and counts[out] != 1)
    ):
        return None
    coeff = _affine(f.equations[client], params)[memory]
    choices = [n for n in sorted(_names(coeff) & private) if _factor(coeff, n)]
    if len(choices) != 1:
        return None
    gain = choices[0]
    # A single textual occurrence can scale an entire sum. The gain must
    # multiply the memory alone, never the receiver decay or another term.
    if any(gain in _names(expr) for k, expr in terms.items() if k != memory):
        return None
    # Keep conversion factors multiplying the response or the decay fixed.
    # In a product of two free nuisance parameters retain at most one.
    blocked = _names(terms[memory]) | _names(terms[receiver])
    nuisance = []
    for n in sorted((_names(full) & private) - blocked):
        try:
            _affine(full, _names(full) - {receiver, *nuisance, n})
        except _NonAffine:
            continue
        nuisance.append(n)
    return {
        **lag,
        "upstream": source,
        "memory": memory,
        "readout": out,
        "downstream": receiver,
        "gain": gain,
        "nuisance": nuisance,
    }


def inventory(contract: dict, spec: dict, free: set[str]) -> list[dict]:
    """Enumerate supported paths by topology, regardless of scientific labels."""
    if contract.get("mode") != "system" or contract.get("balance"):
        return []
    edges = spec["graph"]["sources"]
    f = Family(spec, contract["targets"])
    paths = []
    for m in sorted(set(f.rules) - set(f.targets)):
        for src in sorted(set(edges[m]) & set(f.targets)):
            try:
                path = _local(f, edges, m, src, free)
            except (_NonAffine, _ExpansionLimit):
                continue
            if not path:
                continue
            dst = path["downstream"]
            cut = edges | {m: []}
            if _witness(cut, src, dst, set()):
                continue
            drivers = [
                d
                for d in sorted(contract["external_inputs"])
                if _witness(edges, d, src, set()) and not _witness(cut, d, dst, set())
            ]
            if drivers:
                paths.append(path | {"drivers": drivers})
    return paths


def key(pair: dict) -> tuple:
    return tuple(pair[k] for k in ("driver", "on", "off", "start"))


def contrasts(path: dict, report: dict) -> list[dict]:
    """Require matched measured inputs to the lag, across all comparable pairs."""
    pairs = [
        p
        for p in report["contrasts"]["pairs"]
        if p["driver"] in path["drivers"] and not p["changed_auxiliaries"]
    ]
    upstream = {
        key(p) for p in pairs if p["target"] == path["upstream"] and p["adequate"]
    }
    downstream = [
        p for p in pairs if p["target"] == path["downstream"] and p["informative"]
    ]
    if not downstream or any(key(p) not in upstream for p in downstream):
        return []
    if all(
        abs(p["predicted"] / p["observed"] - 1) <= POLICY["max_relative_peak_error"]
        for p in downstream
    ):
        return []
    return downstream


def _grid(e, path, p, caps, pairs, steps):
    """Recover affine columns and check superposition away from the origin."""
    stock = path["downstream"]
    gain = path["gain"]
    model = solver._Rollout(e.graph, e.formula, [stock], steps)
    records = [model.record(r) for r in e.rows]
    ids = [r.trajectory_id for r in e.rows]
    units = {gain: p[gain], **{n: max(1.0, abs(p[n])) for n in path["nuisance"]}}

    def predict(offset):
        q = p | {
            n: p[n] + u * z for (n, u), z in zip(units.items(), offset, strict=True)
        }
        values = model.run(records, [q[k] for k in model.parameters])
        return [a[0] for a, _ in values]

    nominal = predict(np.zeros(len(units)))
    # Subtracting nearby forecasts can erase a tiny but unconstrained
    # nuisance column. Differentiate the recurrence, including its initial map.
    indices = [model.parameters.index(n) for n in units]
    vector = [p[k] for k in model.parameters]
    functions = {}
    slopes = []
    for y, (flow, args) in zip(nominal, records, strict=True):
        if len(y) not in functions:
            functions[len(y)] = _derivative(flow, model.ca)
        jac = np.asarray(functions[len(y)](vector, *args))
        slopes.append(jac[:, indices] * np.array(list(units.values())))
    offset = np.cos(np.arange(len(units)) + 1.0)
    gap = max(
        float(np.max(abs(a + b @ offset - c)))
        for a, b, c in zip(nominal, slopes, predict(offset), strict=True)
    )
    sd = e.scales[stock]
    if not np.isfinite(gap) or gap > 1e-8 * sd:
        raise ArithmeticError("affine replay disagrees")
    bands = []
    for pair in pairs:
        i, j = (ids.index(pair[k]) for k in ("on", "off"))
        start = pair["start"]
        obs = np.subtract(e.rows[i].targets[stock], e.rows[j].targets[stock])
        at = start + int(np.argmax(abs(obs[start:])))
        delta = nominal[i][at] - nominal[j][at]
        slope = slopes[i][at] - slopes[j][at]
        if abs(delta) <= 1e-10 * max(abs(nominal[i][at]), abs(nominal[j][at]), sd):
            raise ArithmeticError("unresolved gain response")
        # After cutting the lag there is no path from the changed forcing.
        # Equal initial data and all other schedules imply exact cancellation
        # of the nuisance directions and of the gain-independent component.
        if max(abs(delta - slope[0]), np.max(abs(slope[1:]), initial=0.0)) > 1e-7 * abs(
            delta
        ):
            raise ArithmeticError("contrast not isolated")
        ratio = delta / obs[at]
        bands.append(
            (
                ratio,
                np.r_[ratio, np.zeros(len(units) - 1)],
                POLICY["max_relative_peak_error"],
            )
        )
    residual = [
        (a[1:] - r.targets[stock][1:]) / sd
        for a, r in zip(nominal, e.rows, strict=True)
    ]
    result = gain_interval.assess(residual, [b[1:] / sd for b in slopes], caps, bands)
    if result["status"] == "abstain":
        raise ArithmeticError("unsupported affine design")
    for row, tid in zip(result["events"], ids, strict=True):
        row["trajectory_id"] = tid
    return result | {"substeps": steps, "superposition_error": gap}


def assess(e, path: dict, parameters: dict, anchors: list, pairs: list) -> dict:
    """Screen the fixed-rate relaxation independently on both rollout grids."""
    stock = path["downstream"]
    limits = [fit_protection.limits(a)["events"] for a in anchors]
    caps = [
        min(c[r.trajectory_id][stock] for c in limits) + fit_protection.ROUND_OFF
        for r in e.rows
    ]
    result = {
        "scope": "fixed_rates_and_upstream",
        "fixed": sorted(set(parameters) - {path["gain"], *path["nuisance"]}),
        "coordinate": "fractional_gain_change",
        "excluded": False,
        "grids": [],
    }
    if not parameters[path["gain"]]:
        return result | {"reason": "inactive_gain"}
    try:
        for steps in solver.replay_grid(e.substeps):
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                result["grids"].append(_grid(e, path, parameters, caps, pairs, steps))
    except (ArithmeticError, RuntimeError) as exc:
        return result | {"reason": str(exc)[:140]}
    a, b = result["grids"]

    def conflicts(grid):
        return [r["trajectory_id"] for r in grid["events"] if r["excluded"]]

    if (
        a["status"] != b["status"]
        or a["reason"] != b["reason"]
        or conflicts(a) != conflicts(b)
        or any(
            abs(x["nominal_ratio"] - y["nominal_ratio"]) > 1e-5
            for x, y in zip(a["pairs"], b["pairs"], strict=True)
        )
        or any(
            abs(x["minimum_mse_given_pairs"] - y["minimum_mse_given_pairs"]) > 1e-6
            for x, y in zip(a["events"], b["events"], strict=True)
            if x["minimum_mse_given_pairs"] is not None
            and y["minimum_mse_given_pairs"] is not None
        )
    ):
        return result | {"reason": "grid_disagreement"}
    return result | {
        "excluded": b["excluded"],
        "reason": b["reason"],
        "conflicts": conflicts(b),
        "pair_interval": b["pair_interval"],
    }
