"""Post-selection counterexamples on constant drives. No simulated truths or refits.

For a scalar level with affine upstream dynamics, test quadratic boundary
sources at two sets of equilibria. Every proposed constant signal must be in
the measured marginal range. Check direct rollout from each actual observed
start with the fitted common latent preparation, not from an invented point.
Failure to find a counterexample is inconclusive.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import null_space

from scripts.discovery_llm import protocol as p
from scripts.feedback_paths.integrate import inputs
from scripts.graph_release import locks
from scripts.information_revision import serve, upstream
from scripts.model_discovery import inputs as public_data
from scripts.scratch_transfer import registry

from . import method, selector, validate


def polynomial(fun, n):
    """Recover the quadratic coefficient matrix using polarization."""
    eye = np.eye(n)
    a = fun(np.zeros(n))
    b = np.array([(fun(e) - fun(-e)) / 2 for e in eye])
    q = np.zeros((n, n))
    for i in range(n):
        q[i, i] = (fun(eye[i]) + fun(-eye[i])) / 2 - a
        for j in range(i):
            q[i, j] = q[j, i] = (
                fun(eye[i] + eye[j]) - fun(eye[i]) - fun(eye[j]) + a
            ) / 2
    return a, b, q


def alternatives(fun, anchor, basis, lo, hi):
    """Try a stationary point and negative curvature, never an optimizer."""

    def u(w):
        return anchor + basis @ w

    n = basis.shape[1]
    if not n:
        yield anchor
        return
    _, b, q = polynomial(lambda w: fun(u(w)), n)
    w = np.linalg.lstsq(2 * q, -b, rcond=1e-10)[0]
    yield u(w)
    values, axes = np.linalg.eigh(q)
    if values[0] < -1e-10:
        for direction in (1, -1):
            v = direction * basis @ axes[:, 0]
            radius = min(
                (
                    (high - a if dv > 0 else low - a) / dv
                    for a, dv, low, high in zip(anchor, v, lo, hi, strict=True)
                    if abs(dv) > 1e-12
                ),
                default=0,
            )
            if radius > 0:
                yield anchor + 0.5 * radius * v


def challenges(aliases: dict, point: dict, target: str, lo, hi):
    """Return in-range conditions of negative steady boundary forcing, if any."""
    if not point or "model" not in point or point.get("addition"):
        return []
    flows = point["model"]["flows"]
    if any(f["shape"] != "level" for f in flows):
        return []
    ys, us, start, rhs = validate.system(aliases, point)
    for flow in flows:
        args = flow["factors"]
        for tag in flow["effects"]:
            if tag[1:] == target:
                if args.count(target) > 1 or len(args) - args.count(target) > 2:
                    return []
            elif len(args) > 1 or target in args:
                return []
    if not us or not start:
        return []
    i = ys.index(aliases[target])
    m = len(ys) + len(start) - 1
    n = len(us)

    def rates(x, u):
        return np.asarray(rhs(np.insert(x, i, 0.0), u))

    def driver(x, u):
        return np.delete(rates(x, u), i)

    zero = np.zeros(m)
    origin = np.zeros(n)
    d = driver(zero, origin)
    h = np.column_stack([driver(v, origin) - d for v in np.eye(m)])
    g = np.column_stack([driver(zero, v) - d for v in np.eye(n)])
    if max(np.linalg.eigvals(h).real) >= -1e-10:
        return []
    a = -np.linalg.solve(h, d)
    mat = -np.linalg.solve(h, g)

    def boundary(u):
        return rates(a + mat @ u, u)[i]

    result = []
    for fixed in (True, False):
        if fixed:
            known = mat[-len(start) :]
            required = start - a[-len(start) :]
            anchor = np.linalg.lstsq(known, required, rcond=1e-10)[0]
            if not np.allclose(known @ anchor, required, rtol=0, atol=1e-10):
                continue
            basis = null_space(known, rcond=1e-10)
        else:
            anchor, basis = origin, np.eye(n)
        for u in alternatives(boundary, anchor, basis, lo, hi):
            if not (np.all(u >= lo) and np.all(u <= hi)):
                continue
            force = boundary(u)
            if force >= -1e-10:
                continue
            other = a + mat @ u
            decay = force - rhs(np.insert(other, i, 1.0), u)[i]
            if decay <= 1e-10:
                continue
            result.append(
                {
                    "mode": "prepared" if fixed else "limiting",
                    "drive": dict(zip(us, u.tolist(), strict=True)),
                    "steady_upstream": other.tolist(),
                    "boundary_source": float(force),
                    "decay": float(decay),
                    "asymptote": float(force / decay),
                }
            )
    return result


def probe(t, route, *, cycles=2):
    """Use equal grids and inputs only. Compare the constrained service separately."""
    ys = t.brief.task.domains
    origins = [t.brief.keys[k] for k in t.brief.u]
    if (
        not origins
        or t.rows[0]["covariates"]
        or any(row["time"] != t.rows[0]["time"] for row in t.rows)
    ):
        return []
    point = route["selected"]
    scale, duration = validate.units(t.rows)
    q = inputs(t.rows[0])
    clock = q["time"]
    q["time"] = [clock[0]] + [
        t0 + cycle * (clock[-1] - clock[0])
        for cycle in range(cycles)
        for t0 in clock[1:]
    ]
    starts = {p.digest((r := inputs(row))["initial"]): r["initial"] for row in t.rows}
    series = [
        [
            v / scale[k]
            for row in t.rows
            for v in (row["inputs"] | row["auxiliaries"])[k]
        ]
        for k in origins
    ]
    lo, hi = np.asarray(list(map(min, series))), np.asarray(list(map(max, series)))
    out = []
    for target in t.brief.y:
        name = t.brief.keys[target]
        if ys[name] != "nonnegative":
            continue
        for alt in challenges(t.brief.keys, point, target, lo, hi):
            drive = {k: v * scale[k] for k, v in alt["drive"].items()}
            const = {
                key: {k: [drive[k]] * len(q["time"]) for k in q[key]}
                for key in ("inputs", "auxiliaries")
            }
            records = []
            eq = validate.system(t.brief.keys, point)
            for start in starts.values():
                ask = q | const | {"initial": start}
                curve = validate.replay(eq, (scale, duration), ask)[name]
                locations = np.flatnonzero(curve < -1e-10 * scale[name])
                first = q["time"][locations[0]] if len(locations) else None
                issued, failures = serve.answer(t, route, ask)
                y = issued["curve"]["targets"][name]
                records.append(
                    {
                        "start": start,
                        "first_negative": first,
                        "minimum": float(min(curve)),
                        "end": float(curve[-1]),
                        "attempts": failures,
                        "served": issued["served"],
                        "substitution": issued["curve"]["fallback"],
                        "served_min": min(y),
                        "served_end": y[-1],
                        "supported": issued["supported"],
                    }
                )
            out.append(
                alt
                | {
                    "target": target,
                    "physical_inputs": drive,
                    "duration": q["time"][-1] - q["time"][0],
                    "starts": records,
                }
            )
    return out


def run(public: Path, root: Path, pin: str, dest: Path, *, verify=False):
    train = p.load(root / "training/lock.json", pin)
    if train["method"] != p.digest(method.version()):
        raise ValueError("Different estimator")
    reg = p.save(
        dest / "plan.json",
        {
            "training": pin,
            "method": train["method"],
            "source": p.sha(Path(__file__)),
            "integration": p.sha(Path(validate.__file__)),
            "cycles": 2,
            "policy": "crossfit",
        },
        verify=verify,
    )
    table = registry.cases(public, train["manifest"])
    results = {}
    cache = {}
    for job, meta in train["jobs"].items():
        sid, _ = job.split("/")
        home = root / "jobs" / job
        case = p.load(home / "case.json", meta["decision"])
        route = upstream.model(home, case, "crossfit")
        if route == upstream.model(home, case, selector.BASE):
            continue
        packet, request = registry.public_paths(public, table[sid])
        data = public_data.load(packet, request)
        if data.identity != case["inputs"]:
            raise ValueError("Inputs differ")
        key = p.digest([route, data.identity])
        if key not in cache:
            cache[key] = probe(data.data, route)
        results[job] = p.save(
            dest / job / "boundaries.json",
            locks.plain(
                {"registration": reg, "job": job, "input": key, "checks": cache[key]}
            ),
            verify=verify,
        )
    return p.save(dest / "index.json", {"plan": reg, "jobs": results}, verify=verify)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("public", "root", "pin", "dest"):
        parser.add_argument("--" + k, type=str if k == "pin" else Path, required=True)
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
