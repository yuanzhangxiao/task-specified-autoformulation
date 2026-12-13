"""Training-only proposals for one observed target and arbitrary supplied signals.

Two complementary screens nominate explicit first-order ODEs. Weak regression
finds sparse level, difference and coordinate-shift supports. Fixed-rate
linear projection compares delayed input responses and one additional product.
Neither screen optimizes a continuous rate or chooses the forecast winner.
"""

from __future__ import annotations

from itertools import combinations_with_replacement, product

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import public_latent_equations as lag
from autoformalism.research import public_signal_equations as scalar
from autoformalism.research.freeze_contract import CHANNEL
from autoformalism.research.trajectory_function_fitting import _rows, validate_formula


def _prefix(channels: set[str]) -> str:
    prefix = "p"
    while any(s.startswith(prefix) for s in channels):
        prefix += "p"
    return prefix


def _proposal(family, target, equations, parameters, rules, initials, evidence):
    """Derive the graph from the expressions, including any changed coordinate."""
    if not evidence.get("coordinate"):
        rules[target] = {"mode": "observed_initial", "channel": target}
    parser = RestrictedParser()
    graph = {
        "variable_types": {
            n: "differential" if n in rules else "algebraic" for n in equations
        },
        "sources": {
            n: sorted(parser.parse(expr, location=n).symbols - parameters.keys())
            for n, expr in equations.items()
        },
        "initializers": rules,
    }
    formula = validate_formula(
        graph,
        {"equations": equations, "initializers": initials, "parameters": parameters},
    )
    return {"family": family, "graph": graph, "formula": formula, "evidence": evidence}


def _sparse(rows, target, units, prefix, energy):
    """Pool squared errors to avoid overweighting a nearly constant event."""
    for extended in (False, True):
        result = scalar.search(
            rows, target, units, allow_increments=extended, finalists=24, max_nfev=0
        )
        for m in result["models"]:
            params, rates, shifts, inputs = {}, [], [], []
            for i, term in enumerate(m["terms"]):
                name = f"{prefix}b{i}"
                params[name] = term["coefficient"]
                channels = term["channels"]
                if term["kind"] == "increment":
                    inputs.extend(channels)
                    shifts.append(f"{name}*{channels[0]}")
                else:
                    rates.append(f"{name}*({'-'.join(channels)})" if channels else name)
            if extended != bool(shifts) or not rates:
                continue
            try:
                with np.errstate(over="raise", invalid="raise"):
                    error = sum(
                        np.sum(
                            (
                                scalar.forecast(
                                    m, r["time"], r["targets"][target][0], r["supplied"]
                                )
                                - r["targets"][target]
                            )
                            ** 2
                        )
                        for r in rows
                    )
            except FloatingPointError:
                continue
            state = prefix + "z" if shifts else target
            eq = {state: "+".join(rates)}
            rules, initials = {}, {}
            if shifts:
                shift = "+".join(shifts)
                eq[target] = f"{state}+{shift}"
                rules[state] = {
                    "mode": "map",
                    "public_initials": sorted([target, *inputs]),
                    "state_initials": [],
                }
                initials[state] = f"{target}-({shift})"
            yield _proposal(
                "coordinate_shift" if shifts else "sparse_levels",
                target,
                eq,
                params,
                rules,
                initials,
                {
                    "support": m["id"],
                    "coordinate": state if shifts else None,
                    "weak_rmse": m["weak_rmse"],
                    "screen_nmse": float(error / energy),
                    "screen": "interval least squares then free training forecast",
                    "supports_examined": result["diagnostics"]["enumerated"],
                },
            )


def _project(matrix, observed):
    """Solve a single linear proxy at given rates, rescaling unequal units."""
    scales = np.linalg.norm(matrix, axis=0)
    scales[scales == 0] = 1
    gains = np.linalg.lstsq(matrix / scales, observed, rcond=1e-10)[0] / scales
    residual = matrix @ gains - observed
    return float(residual @ residual), gains.tolist()


def _profile(events, names, center, origin, *, joint=False):
    """Reuse the exact forced response columns across driver assignments."""
    span = max(e.time[-1] - e.time[0] for e in events)
    step = max(np.diff(e.time).max() for e in events)
    grid = np.unique(np.geomspace(1 / span, 1 / step, 5))
    indices = range(len(names))
    pairs = list(combinations_with_replacement(indices, 2))
    signals = []
    for event in events:
        x = event.signals - origin
        signals.append(np.column_stack([x, *(x[:, i] * x[:, j] for i, j in pairs)]))
    best = {}
    for feedback in grid:
        residual = np.concatenate(
            [
                e.target
                - center
                - (e.target[0] - center) * np.exp(-feedback * (e.time - e.time[0]))
                for e in events
            ]
        )
        # One column for each possible filter and one for each shared initial.
        options = list(product(indices, grid))
        drivers = [i for i, _ in options]
        rates = [feedback, *(pole for _, pole in options)]
        design = np.vstack(
            [
                lag._design(e.time, x, drivers, rates)
                for e, x in zip(events, signals, strict=True)
            ]
        )
        base = 1 + len(names)
        start = base + len(pairs)
        for family in lag.families(names):
            if joint and len(set(family)) != 2:
                continue
            assignments = (
                ((p, p) for p in grid) if joint else product(grid, repeat=len(family))
            )
            for poles in assignments:
                # Equal poles alias the two free initial coefficients.
                if not joint and len(set(poles)) < len(poles):
                    continue
                if len(set(family)) < len(family) and poles[0] > poles[1]:
                    continue
                columns = [
                    options.index((names.index(d), p))
                    for d, p in zip(family, poles, strict=True)
                ]
                matrix = design[
                    :,
                    [
                        *range(base),
                        *(start + c for c in columns),
                        *(
                            start + len(options) + c
                            for c in (columns[:1] if joint else columns)
                        ),
                    ],
                ]
                error, gains = _project(matrix, residual)
                if family in best and error >= best[family][0]:
                    continue
                best[family] = (
                    error,
                    gains,
                    feedback,
                    poles,
                    matrix,
                    residual,
                    design[:, base:start],
                )
    for family, (
        error,
        gains,
        feedback,
        poles,
        matrix,
        residual,
        extra,
    ) in best.items():
        yield family, feedback, poles, gains, error, None, None
        # Try one interaction at the same rates. The proxy interpolates product
        # samples. The actual ODE multiplies the current interpolated signals.
        revised = []
        for pair, term in zip(pairs, extra.T, strict=True):
            loss, coef = _project(np.column_stack([matrix, term]), residual)
            if loss < 0.95 * error:
                revised.append((loss, pair, coef))
        if revised:
            loss, pair, coef = min(revised)
            yield family, feedback, poles, coef, loss, pair, error


def _memory(rows, target, names, prefix, energy, *, joint=False):
    events = scalar._events(rows, target, names)
    center = float(np.mean([e.target[0] for e in events]))
    origin = np.mean([e.signals[0] for e in events], axis=0)
    inputs = [f"({n}-({float(c)}))" for n, c in zip(names, origin, strict=True)]
    for drivers, feedback, poles, gains, error, pair, parent in _profile(
        events, names, center, origin, joint=joint
    ):
        params = {}

        def parameter(name, value, params=params):
            params[prefix + name] = float(value)
            return prefix + name

        rates = [
            parameter("b", gains[0]),
            f"-exp({parameter('r', np.log(feedback))})*({target}-({center}))",
        ]
        for i, signal in enumerate(inputs):
            rates.append(f"{parameter(f'b{i}', gains[1 + i])}*{signal}")
        eq, rules, initials = {}, {}, {}
        start = 1 + len(names)
        for i, (driver, pole) in enumerate(zip(drivers, poles, strict=True)):
            if joint and i:
                # Equal poles permit one state, two gains and one initial value.
                gain = parameter("g1", gains[start + 1])
                eq[prefix + "z0"] += f"+{gain}*{inputs[names.index(driver)]}"
                continue
            state = f"{prefix}z{i}"
            gain = parameter(f"g{i}", gains[start + i])
            decay = parameter(f"r{i}", np.log(pole))
            eq[state] = f"{gain}*{inputs[names.index(driver)]}-exp({decay})*{state}"
            initials[state] = parameter(f"c{i}", gains[start + len(drivers) + i])
            rules[state] = {"mode": "value", "scope": "shared_training"}
            rates.append(state)
        if pair:
            i, j = pair
            rates.append(f"{parameter('q', gains[-1])}*{inputs[i]}*{inputs[j]}")
        eq[target] = "+".join(rates)
        yield _proposal(
            ("joint_" if joint else "")
            + ("product_revision" if pair else f"memory_{len(drivers)}"),
            target,
            eq,
            params,
            rules,
            initials,
            {
                "drivers": list(drivers),
                **({"joint": True} if joint else {}),
                "screen_nmse": float(error / energy),
                "screen": "fixed-rate linear least squares on training forecasts"
                + (" with interpolated product samples" if pair else ""),
                "product": [names[i] for i in pair] if pair else None,
                "parent_screen_nmse": float(parent / energy) if pair else None,
            },
        )


def generate(prompt: str, rows: list[dict], limit: int) -> list[dict]:
    """Give each family a slot before taking its next proxy-ranked alternative."""
    training = _rows(rows, "train")
    first = training[0]
    if len(first.targets) != 1 or limit <= 0:
        raise ValueError("Expected one target and a positive proposal limit")
    (target,) = first.targets
    names = sorted(first.inputs | first.auxiliaries)
    units = {n: u for n, _, u in CHANNEL.findall(prompt)}
    if set(units) != {target, *names}:
        raise ValueError("Public channels or units differ from training data")
    prefix = _prefix(set(units))
    records = [
        {
            "id": r.trajectory_id,
            "time": r.time,
            "targets": r.targets,
            "supplied": r.inputs | r.auxiliaries,
        }
        for r in sorted(training, key=lambda r: r.trajectory_id)
    ]
    values = np.concatenate([r["targets"][target] for r in records])
    energy = max(float(np.sum((values - values.mean()) ** 2)), len(values) * 1e-16)
    pool = [
        *_sparse(records, target, units, prefix, energy),
        *_memory(records, target, names, prefix, energy),
    ]
    # One percent relative slack lets a smaller support win a near tie.
    result = []
    while pool and len(result) < limit:
        represented = set()
        while len(result) < limit:
            choices = [r for r in pool if r["family"] not in represented]
            if not choices:
                break
            best = min(r["evidence"]["screen_nmse"] for r in choices)
            tied = [
                r
                for r in choices
                if r["evidence"]["screen_nmse"] <= 1.01 * best + 1e-14
            ]
            winner = min(
                tied,
                key=lambda r: (
                    len(r["formula"]["parameters"]),
                    r["evidence"]["screen_nmse"],
                ),
            )
            result.append(winner)
            represented.add(winner["family"])
            pool.remove(winner)
    return result
