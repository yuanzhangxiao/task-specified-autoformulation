"""Enumerate only bindings supported by the parsed scope and the fitting data."""

from __future__ import annotations

from itertools import permutations, product

import numpy as np
from scipy.optimize import least_squares, nnls

from scripts.forecast_all import reference, score
from scripts.graph_release import language, topology
from scripts.orion_signed import joint
from scripts.shape_response import coupling, landmarks, profile, waves


def contracts(text, rows):
    """An eligibility test independent of a packet's name and prior fit outcomes."""
    if not rows:
        raise ValueError("Empty fitting subset")
    signals = landmarks.support(rows)
    if (
        len(signals) != 1
        or len(rows[0]["targets"]) != 2
        or any(r["covariates"] for r in rows)
    ):
        return {"status": "unsupported_structure"}
    try:
        d = profile.normalize(rows, signals[0])
    except ValueError:
        return {"status": "unsupported_clock"}
    scope = reference.roles(text, rows)
    permitted = scope["permitted"]
    if scope["basis"] not in ("explicit", "parsed"):
        return {"status": "unsupported_specification"}
    details = None
    if scope["basis"] == "parsed":
        _, details = joint.prose_reader.incumbent(text, rows)
        required, forbidden = topology.public_clauses(details)
    else:
        raw = language.interpret(text, rows)
        required, forbidden = raw["required"], raw["excluded"]
    removal = (details or {}).get("removal")
    q = rows[0]
    labels = sorted(q["targets"])
    base = set(labels) | set(q["inputs"])
    if removal:
        if removal["baseline"] not in q["auxiliaries"]:
            return {"status": "unavailable_loss"}
        base.add(removal["baseline"])
    if any(not base <= set(permitted[k]) for k in labels):
        return {"status": "prohibited_edge"}
    extra = sorted(set(q["inputs"]) - {d["driver"]})
    if len(extra) > 2 or min(score._scales(rows).values()) <= 0:
        return {"status": "budget_or_constant_output"}
    choices = [list(p) for p in permutations(labels)]
    if removal:
        choices = [p for p in choices if p == [removal["stock"], removal["driver"]]]
    if not choices:
        return {"status": "no_valid_binding"}
    controls = []
    unvaried = []
    for name in extra:
        vals = np.array([r["inputs"][name] for r in rows])
        origin = np.median(vals[:, 0])
        amp = float(np.max(np.abs(vals - origin)))
        if not amp:
            unvaried.append(name)
            amp = 1.0
        controls.append({"name": name, "origin": float(origin), "scale": amp})
    return {
        "status": "ready",
        "driver": d,
        "extra": controls,
        "unvaried": unvaried,
        "domains": scope["domains"],
        "removal": removal,
        "orders": choices,
        "layout": {
            "initial": labels,
            "inputs": sorted(q["inputs"]),
            "auxiliaries": sorted(q["auxiliaries"]),
            "covariates": [],
        },
        "scales": score._scales(rows),
        "clauses": sorted([sorted(list(f) for f in group) for group in required]),
        "forbidden": [list(f) for f in sorted(forbidden)],
        "required_inputs": (details or {}).get("required_inputs", []),
        "paths": (details or {}).get("required_paths", []),
    }


def core(c, rows, targets):
    """Use repeated measured starts as the reference and infer response signs."""
    d = c["driver"]
    y = np.array([[r["targets"][k] for k in targets] for r in rows], float).transpose(
        0, 2, 1
    )
    center = np.median(y[:, 0], axis=0)
    v = waves.stimuli(d, rows)
    active = np.any(v, axis=1)
    for a in c["extra"]:
        keep = np.array(
            [np.all(np.asarray(r["inputs"][a["name"]]) == a["origin"]) for r in rows]
        )
        if np.sum(active & keep) >= 3:
            active = active & keep
    obs = y[active] - center
    top = np.take_along_axis(obs, abs(obs).argmax(axis=1)[:, None, :], axis=1)
    sign = np.where(np.median(top, axis=(0, 1)) >= 0, 1.0, -1.0)
    units = sign * np.array([c["scales"][k] for k in targets])
    z = obs / units
    speed = np.gradient(z, 1.0 / (z.shape[1] - 1), axis=1, edge_order=2)
    cap = 4.0 * np.maximum(
        1.0, np.max(abs(np.stack([z[..., 0], speed[..., 0]])), axis=(1, 2))
    )
    base = None
    rate = np.zeros_like(speed[..., 0])
    if c["removal"]:
        rname = c["removal"]["baseline"]
        values = np.array([r["auxiliaries"][rname] for r in rows])
        base = {
            "name": rname,
            "origin": float(np.median(values[:, 0])),
            "weight": float(d["duration"] / units[0]),
        }
        rate = (values[active] - base["origin"]) * base["weight"]
    graph = {
        "targets": targets,
        "layout": c["layout"],
        "driver": {k: v for k, v in d.items() if k != "events"},
        "loss": base,
        "external": c["extra"],
        "center": center.tolist(),
        "units": units.tolist(),
        "cap": cap.tolist(),
        "orientation": float(-sign[0] * sign[1]),
    }
    return graph, v[active], z, speed, rate


def source(v, y, demand, orientation, depth, slow):
    """Find decay rates by separable least squares with positive flux coefficients."""

    def project(z):
        a, b, lag = np.exp(z)
        q = v
        for _ in range(depth):
            q = coupling._lag(q, a)
        late = q
        for _ in range(slow):
            late = coupling._lag(late, b)
        stored = coupling._lag(y[..., 1], lag)
        basis = np.stack([q, late, -y[..., 0], orientation * stored], axis=-1).reshape(
            -1, 4
        )
        amp = nnls(basis, demand.ravel())[0]
        return amp, basis @ amp - demand.ravel()

    trials = []
    for seed in ((15.0, 4.0, 6.0), (60.0, 10.0, 25.0)):
        fit = least_squares(
            lambda z: project(z)[1],
            np.log(seed),
            bounds=(np.log([2.0, 0.5, 0.25]), np.log([150.0, 60.0, 125.0])),
            max_nfev=25,
        )
        amp, err = project(fit.x)
        a, b, lag = np.exp(fit.x)
        loss = float(np.linalg.norm(err) / max(np.linalg.norm(demand), 1.0e-8))
        trials.append(
            (loss, [float(f) for f in (a, b, amp[0], amp[1], amp[2], amp[3], lag)])
        )
    return min(trials)


def screen(c, rows):
    raw = []
    for targets in c["orders"]:
        g, v, y, speed, aux = core(c, rows, targets)
        links = {}
        for inter in (False, True):
            err, init = coupling.nominate_link(
                y, speed, np.zeros_like(speed), g | {"matrix": np.zeros((2, 2))}, inter
            )
            links[str(inter)] = {"error": float(err), "params": list(map(float, init))}
        for depth, slow in product(range(1, 5), (1, 2)):
            loss, init = source(
                v, y, speed[..., 0] + aux, g["orientation"], depth, slow
            )
            raw.append(
                {
                    "graph": g | {"depth": depth, "slow": slow},
                    "source": init,
                    "source_loss": loss,
                    "links": links,
                    "loss": loss**2
                    + min(link["error"] for link in links.values()) ** 2,
                }
            )
    return sorted(raw, key=lambda r: r["loss"])


def ports(c):
    return [
        list(items)
        for items in product(
            *[
                [[]] if a["name"] in c["unvaried"] else [[0], [1], [0, 1]]
                for a in c["extra"]
            ]
        )
    ]
