"""Resolve pathway contributions without asking a floating-point sum to drive a loop.

Compute the coupled input sensitivity in its original, well-scaled coordinates.
Use this independent total to drive the measured-to-hidden transitions. Never
form the output by adding large counterfactual responses in machine precision.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import casadi as ca
import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import cohort, measure, partition, precision, routes, stability, variations
from .system import System


def integrate(s: System, steps: int):
    """Change the recurrence, preserving the exact variation of each class."""
    m = s.measured
    if m == 0:
        raise ValueError("Use the readout decomposition for algebraic observations")
    j = variations.blocks(s)
    n = len(s.u)
    a, f = j.a[:, :m], j.a[:, m:]
    c, d = j.c[:, :m], j.d
    p = ca.SX.sym("free", s.x.numel(), n)
    pulses = j.c[:, m:]
    g = ca.jacobian(s.rhs, s.x) @ p + ca.vertcat(f, pulses)
    fixed = ca.SX.sym("bypass", m, n)
    driven = ca.SX.sym("drive", s.z, n)
    relay = ca.SX.sym("relay", m, n)
    internal = ca.SX.sym("back", s.z, n)
    ret = ca.SX.sym("return", m, n)
    states = (p, fixed, driven, relay, internal, ret)
    rates = (
        g,
        a @ fixed + f,
        d @ driven + pulses,
        a @ relay + j.b @ driven,
        d @ internal + c @ p[:m, :],
        a @ ret + j.b @ internal,
    )
    joint = ca.vertcat(s.x, *(ca.vec(v) for v in states))
    rhs = ca.vertcat(s.rhs, *(ca.vec(v) for v in rates))
    raw = variations.simulate(s, joint, rhs, steps)
    z = np.zeros((raw.shape[0], len(s.sizes)))
    z[: s.x.numel()] = s.start
    parts = (fixed, relay, ret, p[:m, :], p[:m, :] - fixed)
    describe = ca.Function("out", [joint], [ca.vec(v) for v in parts])
    signal = describe(np.hstack((raw, z)))
    return {
        k: variations.tensor(v, proto)
        for k, v, proto in zip(
            (*routes.PARTS, "full", "internal"), signal, parts, strict=True
        )
    }


def compare(s, steps):
    """Compare *each* component with independent decimal RK stages."""
    try:
        baseline = precision.integrate(s, steps)
        changed = integrate(s, steps)
        error = routes.discrepancies(changed, baseline)
    except ArithmeticError as exc:
        return {"agrees": False, "errors": {}, "failure": str(exc)}
    return {"errors": error, "agrees": max(error.values()) <= measure.MESH}


def run(base, archive, folder, full, pin, *, verify=False):
    roster = cohort.load(base, archive)
    prior = cohort.read(folder / "study", full, roster)
    parts = partition.load(folder / "routes", full, pin, roster)
    out = folder / "balanced"
    with _lock(out):
        stamp = ids.write(
            out / "method.json",
            stability.method(pin) | {"remedy": ids.sha(Path(__file__))},
        )[ids.DIGEST]
        cases = {}
        for k, t in sorted(stability.entries(parts), reverse=verify):
            ticket = {"method": stamp, "key": k, "slot": t}
            r = cohort.receipt(
                out / "items",
                ticket,
                lambda group=roster[k], slot=t, n=prior[k][t]["steps"]: compare(
                    group.build(slot)[0], n
                ),
                verify=verify,
            )
            cases.setdefault(k, {})[t] = r["computed"]
            print(k, t, max(r["computed"]["errors"].values(), default=None), flush=True)
        return ids.write(out / "manifest.json", {"method": stamp, "tasks": cases})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("full")
    cli.add_argument("routes")
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    print(
        run(
            args.base,
            args.archive,
            args.folder,
            args.full,
            args.routes,
            verify=args.verify,
        )[ids.DIGEST]
    )
