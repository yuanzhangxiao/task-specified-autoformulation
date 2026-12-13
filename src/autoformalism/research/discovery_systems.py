"""Propose coupled relaxations from public paths and measured rate changes.

The proxy uses observed target histories only to rank small supports and initialize
parameters. The final solver regenerates those histories from time zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research.trajectory_function_fitting import _rows, validate_formula


@dataclass(frozen=True)
class _Term:
    expression: str
    samples: np.ndarray


@dataclass(frozen=True)
class _Support:
    terms: tuple[str, ...]
    gains: list[float]
    loss: float
    tau: float
    floor: float | None


def _history(
    raw: np.ndarray, times: np.ndarray, tau: float, *, shared=False
) -> np.ndarray:
    """Initialize a screening filter per event or with one shared mean."""
    out = raw.copy()
    if shared:
        out[:, 0] = raw[:, 0].mean()
    for j, step in enumerate(np.diff(times, axis=1).T):
        retain = np.exp(-step / tau)
        avg = (raw[:, j] + raw[:, j + 1]) / 2
        out[:, j + 1] = retain * out[:, j] + (1 - retain) * avg
    return out


def _rank(y, times, terms, required, width, taus, floor, nonlinear, *, positive=True):
    """Fit a proxy for the driving level y + tau*y' on each small support."""
    optional = sorted(set(terms) - set(required))
    sd = max(float(y.std()), 1e-8)
    slopes = np.stack([np.gradient(x, t) for x, t in zip(y, times, strict=True)])
    best = None
    tried = 0
    for tau in taus:
        desired = y + tau * slopes if tau else y
        active = np.ones_like(y, dtype=bool) if floor is None else desired > floor
        if not active.any():
            continue
        for extra in combinations(optional, min(width, len(optional))):
            base = tuple(required) + extra
            for index in range(len(base)) if nonlinear else [None]:
                keys = base + ((base[index] + "^2",) if index is not None else ())
                matrix = np.column_stack(
                    [
                        np.ones(y.size),
                        *[
                            (
                                terms[k[:-2]].samples ** 2
                                if k.endswith("^2")
                                else terms[k].samples
                            ).ravel()
                            for k in keys
                        ],
                    ]
                )
                mask = active.ravel()
                beta = np.linalg.lstsq(matrix[mask], desired.ravel()[mask], rcond=1e-8)[
                    0
                ]
                tried += 1
                if positive and any(beta[i + 1] <= 0 for i in range(len(required))):
                    continue
                level = (matrix @ beta).reshape(y.shape)
                if floor is not None:
                    level = np.maximum(level, floor)
                # Compare standardized residuals on the rate or readout scale.
                error = float(np.mean(((level - desired) / ((tau or 1) * sd)) ** 2))
                if best is None or error < best.loss:
                    best = _Support(keys, beta.tolist(), error, float(tau), floor)
    return best, tried


def _calibrate(rows, names):
    times = np.array([row.time for row in rows])
    signals = [r.inputs | r.auxiliaries | r.targets for r in rows]
    obs = {n: np.array([s[n] for s in signals], dtype=float) for n in names}
    # A reference for a quiet level requires at least two unforced events.
    quiet = [
        i for i, row in enumerate(rows) if all(not any(x) for x in row.inputs.values())
    ]
    tail = max(1, times.shape[1] // 5)
    rest = (
        {n: float(np.median(x[quiet, -tail:].mean(axis=1))) for n, x in obs.items()}
        if len(quiet) >= 2
        else {}
    )
    terms = {}
    for name, x in obs.items():
        sd = float(x.std())
        if sd > 1e-8:
            center = 0.0 if name in rows[0].inputs else rest.get(name, float(x.mean()))
            terms[name] = _Term(f"(({name}-({center}))/{sd})", (x - center) / sd)
    return obs, terms, times, rest


def _build(contract, obs, terms, times, rest, route, width, floor_mode, nonlinear):
    """Compile one set of proxy winners into a joint causal graph."""
    targets = sorted(contract["targets"])
    paths = contract["required_paths"]
    shared = contract.get("initialization_mode") == "common_hidden_preparation"
    positive = contract.get("directions") != []
    dt = float(np.median(np.diff(times, axis=1)))
    scale = float(np.sqrt(dt * np.median(times[:, -1] - times[:, 0])))
    tau_grid = [scale / 2, scale, scale * 2, scale * 4]
    prefix = "auto"
    loss = contract.get("removal")
    while any(n.startswith(prefix) for n in obs) or (
        loss and loss["name"].startswith(prefix)
    ):
        prefix += "x"
    params, equations, rules, initial = {}, {}, {}, {}
    assigned, memories, offsets = [], {}, {}
    need = {n: [] for n in targets}
    lag = {}
    terms = terms.copy()
    if loss:
        x = loss["driver"]
        if x not in terms or obs[x].min() < 0 or obs[loss["baseline"]].min() < 0:
            return None
        # Filtering the level preserves a nonnegative contribution at zero.
        normalizer = float(obs[x].mean())
        terms[x] = _Term(f"({x}/{normalizer})", obs[x] / normalizer)
    for path in paths:
        x, y = path["source"], path["target"]
        if path["requirement_id"].startswith("composition_"):
            offsets[y] = x
            continue
        if x not in terms:
            return None
        if path["kind"] == "delayed_path" or (
            route == "filtered" and x in contract["external_inputs"]
        ):
            m = f"{prefix}M{len(memories)}"
            memories[m] = x
            lag[x] = m
            terms[m] = _Term(m, _history(terms[x].samples, times, scale, shared=shared))
            if loss and path["requirement_id"] == loss["id"]:
                # Represent an unmeasured loss separately, in the units of the
                # supplied baseline. The stock equation fits the conversion.
                rate, baseline = loss["name"], loss["baseline"]
                gain = prefix + "LossGain"
                params[gain] = max(float(obs[baseline].mean()), 1e-6)
                equations[rate] = f"{baseline}+abs({gain})*{m}"
                terms[rate] = _Term(
                    f"(-{rate})", -(obs[baseline] + params[gain] * terms[m].samples)
                )
                need[y].append(rate)
            else:
                need[y].append(m)
            if path["kind"] == "delayed_path":
                assigned.append(
                    {"requirement_id": path["requirement_id"], "memory_states": [m]}
                )
        else:
            need[y].append(x)

    proxies = {}
    for j, y in enumerate(targets):
        label = f"{prefix}{j}"
        offset = offsets.get(y)
        response = obs[y] if offset is None else obs[y] - obs[offset]
        # Keep the delayed effect distinct and avoid instantaneous output loops.
        exclude = {y, *offsets, *offsets.values(), *lag}
        if loss:
            exclude.update((loss["baseline"], loss["name"], lag[loss["driver"]]))
        available = {k: v for k, v in terms.items() if k not in exclude or k in need[y]}
        floor = None
        if not need[y] and response.min() >= 0:
            floor = rest.get(y, 0.0) if floor_mode == "quiet" else 0.0
        best, tried = _rank(
            response,
            times,
            available,
            need[y],
            width,
            tau_grid if offset is None else [0.0],
            floor,
            nonlinear and not need[y],
            positive=positive,
        )
        if best is None:
            return None
        proxies[y] = {
            "screened": tried,
            "terms": list(best.terms),
            "proxy_loss": best.loss,
            "lower_drive": floor,
        }
        sd = max(float(response.std()), 1e-8)
        center = float(response.mean())
        intercept = label + "a"
        params[intercept] = (best.gains[0] - center) / sd
        pieces = [intercept]
        for i, k in enumerate(best.terms):
            par = label + f"b{i}"
            b = best.gains[1 + i] / sd
            feature = available[k.removesuffix("^2")].expression
            if k.endswith("^2"):
                feature = f"({feature}**2)"
            params[par] = b
            sink = loss and k == loss["name"]
            gain = f"abs({par})" if sink or (positive and k in need[y]) else par
            pieces.append(f"{gain}*{feature}")
        drive = f"({center}+{sd}*({'+'.join(pieces)}))"
        if floor is not None:
            drive = f"max({floor},{drive})"
        if offset is not None:
            equations[y] = f"{offset}+{drive}"
        else:
            rules[y] = {"mode": "observed_initial", "channel": y}
            rate = label + "r"
            params[rate] = float(np.log(scale / best.tau))
            equations[y] = f"exp({rate})/{scale}*({drive}-{y})"

    for m, x in memories.items():
        rate = m + "r"
        params[rate] = 0.0
        equations[m] = f"exp({rate})/{scale}*({terms[x].expression}-{m})"
        if shared:
            initial[m] = m + "initial"
            params[initial[m]] = float(terms[m].samples[0, 0])
            rules[m] = {"mode": "value", "scope": "shared_training"}
        else:
            initial[m] = terms[x].expression
            rules[m] = {"mode": "map", "public_initials": [x], "state_initials": []}
    graph = {
        "sources": {
            n: sorted(RestrictedParser().parse(eq, location=n).symbols - params.keys())
            for n, eq in equations.items()
        },
        "variable_types": {
            n: "differential" if n in rules else "algebraic" for n in equations
        },
        "initializers": rules,
    }
    formula = validate_formula(
        graph, {"equations": equations, "parameters": params, "initializers": initial}
    )
    return {
        "graph": graph,
        "formula": formula,
        "family": f"{route}-{width}-extra-{floor_mode}-"
        + ("quadratic" if nonlinear else "linear"),
        "evidence": {
            "screen": "least squares on implied driving levels",
            "screen_by_target": proxies,
            "memory_drivers": memories,
            "assignments": assigned,
            "quiet_levels": rest,
            "offsets": offsets,
        },
    }


def generate(
    contract: dict, rows: list[dict], limit: int, *, allow_empty_paths: bool = False
) -> list[dict]:
    """Diversify direct and filtered interventions, floors and one curvature edit."""
    training = sorted(_rows(rows, "train"), key=lambda r: r.trajectory_id)
    first = training[0]
    if limit < 1 or any(
        set(contract[k]) != set(v)
        for k, v in [
            ("targets", first.targets),
            ("external_inputs", first.inputs),
            ("auxiliaries", first.auxiliaries),
        ]
    ):
        raise ValueError("Invalid candidate limit or public system roles")
    if (not contract["required_paths"] and not allow_empty_paths) or len(
        {len(r.time) for r in training}
    ) != 1:
        raise ValueError("Expected reviewed paths and a rectangular training panel")
    if any(r.get("expected_sign") == -1 for r in contract.get("directions", [])):
        raise ValueError("This grammar assumes positive required effects")
    names = sorted(first.targets | first.auxiliaries | first.inputs)
    inputs = _calibrate(training, names)
    buckets, seen = {}, set()
    for width in (1, 2, 3):
        for floor in ("quiet", "zero"):
            for route in ("filtered", "direct"):
                for nonlinear in (False, True):
                    item = _build(contract, *inputs, route, width, floor, nonlinear)
                    if item:
                        key = tuple(item["formula"]["equations"].values())
                        if key not in seen:
                            seen.add(key)
                            loss = sum(
                                s["proxy_loss"]
                                for s in item["evidence"]["screen_by_target"].values()
                            )
                            buckets.setdefault((width, route, nonlinear), []).append(
                                (loss, item)
                            )
    # Diversify across support sizes, routes and curvature.
    for bucket in buckets.values():
        bucket.sort(key=lambda pair: pair[0])
    return [
        bucket[i][1] for i in range(4) for bucket in buckets.values() if i < len(bucket)
    ][:limit]
