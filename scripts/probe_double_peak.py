"""Explore shape capacity separately. These refits cannot displace the incumbent."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from scripts import polish_double_peak as p
from scripts import run_double_peak as f


def probe(case, family, initial):
    """Relax relative losses and test if all doses can reverse with one model."""
    m = p.oracle(case)
    _, lo, hi, rate, gains = f.controls(m, family, f.STARTS[0], initial)
    x = m.e.vector(initial)
    x[gains] /= np.exp(x[rate]) / np.sqrt(300.0)

    def physical(u):
        out = u.copy()
        out[gains] *= np.exp(u[rate]) / np.sqrt(300.0)
        return out

    def residual(v, jac=False):
        y = physical(v)
        try:
            with np.errstate(invalid="raise", over="raise", divide="raise"):
                err, feat, a = m.evaluate(m.encode(y), jac)
        except ArithmeticError:
            if jac or not size:
                raise
            return np.full(size[0], 1e6)
        loc = p.local_features(m.meals, err[m.channel], m.e.scale[m.channel])
        # Keep domain and administered-insulin costs; deliberately remove
        # event and phase caps to ask only about representational capacity.
        start = 1 + len(m.e.rows)
        end = start + len(m.e.names) * len(m.records)
        guard = np.vstack([100 * a[start:end], a[-2:]])
        guard[guard[:, 0] >= 0] = 0.0
        stack = np.vstack(
            [
                feat,
                4 * loc,
                err.reshape(-1, err.shape[-1]) / np.sqrt(err[..., 0].size),
                guard,
            ]
        )
        if not jac:
            if not size:
                size.append(len(stack))
            return stack[:, 0]
        g = stack[:, 1:] / m.units
        g[:, rate] += g[:, gains] @ y[gains]
        g[:, gains] *= np.exp(y[rate]) / np.sqrt(300.0)
        return g

    size = []
    res = least_squares(
        residual,
        np.clip(x, lo, hi),
        bounds=(lo, hi),
        jac=partial(residual, jac=True),
        x_scale="jac",
        max_nfev=100,
        ftol=1e-7,
        xtol=1e-8,
    )
    out = physical(res.x)
    # Only U depends on its intercept. Move the offset just enough to satisfy
    # the margin on every fitting and meal-removal sample without changing I.
    a = m.evaluate(m.encode(out))[2]
    idx = 1 + len(m.e.rows) + m.e.names.index("U")
    slacks = a[idx : idx + len(m.records) * len(m.e.names) : len(m.e.names), 0]
    offset = max(0.0, 1e-5 - float(min(slacks)))
    if offset:
        column = m.names.index("auto2a")
        b = out.copy()
        b[column] += 1.0
        d = (
            m.evaluate(m.encode(b))[2][
                idx : idx + len(m.records) * len(m.e.names) : len(m.e.names), 0
            ]
            - slacks
        )
        if not np.allclose(d, 1.0):
            raise ValueError("Unexpected readout scaling")
        out[column] += offset
    return {
        "parameters": dict(zip(m.names, out.tolist(), strict=True)),
        "offset": offset,
        "calls": res.nfev,
        "stop": res.message,
        "success": False,
        "optimizer_success": res.success,
        "diagnostic_only": True,
    }


def _job(args):
    root, plan, case, label, fit = args
    family = label.split("-")[0]
    record = f.checkpoint(
        root / "capacity",
        label,
        f.content_hash([plan, label]),
        partial(probe, f.dp.edit(case, family), family, fit["parameters"]),
    )
    print(label, record["stop"], record["offset"], flush=True)
    return label, record


def run(root: Path, workers: int):
    results = f.sealed_read(root / "results.json")
    if (
        results["artifact_sha256"]
        != "fac85768d4536ba690f4eaf4e367a0ab9e9574dd7775a44c3e9cd9f07a4e4674"
        or not 1 <= workers <= 8
    ):
        raise ValueError("Changed challenge or invalid worker count")
    case, _ = f.intake()
    plan = f.sealed_write(
        root / "capacity-plan.json",
        {
            "upstream": results["artifact_sha256"],
            "code": f.identity()
            | {
                x.name: hashlib.sha256(x.read_bytes()).hexdigest()
                for x in [Path(__file__), Path(p.__file__)]
            },
        },
    )
    with f._lock(root / "capacity"):
        with ProcessPoolExecutor(workers) as pool:
            fits = dict(
                pool.map(
                    _job,
                    [
                        (root, plan, case, k, v)
                        for k, v in sorted(results["fits"].items(), reverse=True)
                    ],
                )
            )
        return f.sealed_write(
            root / "capacity.json", {"plan": plan["artifact_sha256"], "fits": fits}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=f.ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
