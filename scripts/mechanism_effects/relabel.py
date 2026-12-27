"""Supplementary check under a nonlinear hidden reparameterization, all review fits."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import casadi as ca
import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import cohort, measure, variations
from .system import System


def reparameterize(s: System) -> System:
    """w = -H asinh(z), with H an invertible bidiagonal shear."""
    n, m = s.z, s.measured
    h = np.eye(n) + np.eye(n, k=-1) * 0.5
    inverse = np.linalg.solve(h, np.eye(n))
    x = ca.SX.sym("change", m + n)
    z = ca.sinh(-ca.DM(inverse) @ x[m:])
    old = ca.vertcat(x[:m], z) if m else z

    def pull(obj):
        return ca.substitute(obj, s.x, old)

    rates = pull(s.rhs)
    moved = -ca.DM(h) @ (rates[m:] / ca.sqrt(1 + z * z))
    rhs = ca.vertcat(rates[:m], moved) if m else moved
    start = np.vstack((s.start[:m], -h @ np.arcsinh(s.start[m:])))
    obs = None if s.observation is None else pull(s.observation)
    return replace(s, x=x, rhs=rhs, start=start, observation=obs)


def check(s: System, steps: int):
    """Use the original comparison scales, retaining any failed numerical checks."""
    before = variations.integrate(s, steps)
    try:
        after = variations.integrate(reparameterize(s), steps)
        errors = {
            k: float(measure.changes(getattr(after, k), getattr(before, k)).max())
            for k in ("predictions", *measure.OBSERVED, *measure.RELEASED)
        }
        if not all(np.isfinite(v) for v in errors.values()):
            raise ArithmeticError("Nonfinite comparison")
        ok = max(errors.values()) <= measure.MESH
        return {"agrees": ok, "errors": errors}
    except (ArithmeticError, RuntimeError) as exc:
        return {"agrees": False, "failure": str(exc)[:200]}


def run(base, archive, folder, full, *, verify=False):
    roster = cohort.load(base, archive)
    prior = cohort.read(folder / "study", full, roster)
    out = folder / "change"
    with _lock(out):
        pin = ids.write(
            out / "method.json", {"study": full, "source": ids.sha(Path(__file__))}
        )[ids.DIGEST]
        result = {}
        for k in sorted(roster, reverse=verify):
            group = roster[k]
            result[k] = {}
            for slot in sorted(group.labels, reverse=verify):
                receipt = cohort.receipt(
                    out / "records",
                    {"method": pin, "case": k, "slot": slot},
                    lambda g=group, t=slot, n=prior[k][slot]["steps"]: check(
                        g.build(t)[0], n
                    ),
                    verify=verify,
                )
                result[k][slot] = receipt["computed"]
                print(k, slot, receipt["computed"]["agrees"], flush=True)
        return ids.write(out / "manifest.json", {"method": pin, "tasks": result})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("full")
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    print(
        run(args.base, args.archive, args.folder, args.full, verify=args.verify)[
            ids.DIGEST
        ]
    )
