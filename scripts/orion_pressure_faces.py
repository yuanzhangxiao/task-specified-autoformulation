"""Optional one-sided audit for models with few active parameter bounds."""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.cross_response import parents
from scripts.graph_release import locks
from scripts.orion_pressure import audit as methods
from scripts.orion_pressure.__main__ import frozen, implementation, load_model
from scripts.orion_pressure.geometry import decompose


def inward(training: list[np.ndarray], jac: np.ndarray, signs: np.ndarray):
    """Maximize probe/fit RMS in a full-rank linearization over a tangent cone.

    A relative-interior maximum on a face is a leading singular direction
    there. Enumerate active subsets. If a leading subspace is degenerate and
    feasibility is unclear, withhold certification unless dominated.
    """
    flags = np.asarray(signs)
    if (
        flags.ndim != 1
        or jac.shape[1] != len(flags)
        or not np.isin(flags, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid bound directions")
    ix = np.flatnonzero(flags)
    if len(ix) > 6:
        raise ValueError("Too many active constraints for bounded enumeration")
    if decompose(training).rank != len(flags):
        raise ValueError("Need full local column rank")
    best = -1.0
    direction = None
    ambiguous = -1.0
    for count in range(len(ix) + 1):
        for locked in itertools.combinations(ix, count):
            mask = np.ones(len(flags), dtype=bool)
            mask[list(locked)] = False
            if not mask.any():
                continue
            geo = decompose([j[:, mask] for j in training])
            if geo.rank != int(mask.sum()):
                raise ValueError("Ill-conditioned face")
            whitener = geo.basis / geo.singular
            _, s, vt = np.linalg.svd(
                jac[:, mask] @ whitener / math.sqrt(len(jac)), full_matrices=False
            )
            if not np.isfinite(s[0]):
                raise ValueError("Invalid probe sensitivity")
            if s[0] <= best:
                continue
            vec = np.zeros(len(flags))
            vec[mask] = whitener @ vt[0]
            if np.all(flags * vec >= 0):
                direction = vec
            elif np.all(flags * vec <= 0):
                direction = -vec
            else:
                if len(s) > 1 and s[0] - s[1] <= 1e-9 * max(1.0, s[0]):
                    ambiguous = max(ambiguous, float(s[0]))
                continue
            best = float(s[0])
    if direction is None or ambiguous > best + 1e-9:
        raise ValueError("Ambiguous maximizing direction")
    return best, direction


def _replay(model, rows, p):
    cls = (
        methods.CycleSimulation
        if model["protocol"] == methods.cycles.VERSION
        else methods.CubicSimulation
    )
    a, b = model["orientation"]
    data = [methods.Event(e.t, a * e.u, np.full_like(e.t, b * e.y[0])) for e in rows]
    sim = cls(data, 4)
    y = sim.evaluate(p)[0] * b
    return np.split(y, np.cumsum([len(e.t) - 1 for e in data[:-1]]))


def check(model, requests):
    """Apply only to original fitted schedules and the fixed synthetic design."""
    d = methods._design(requests, model)
    probes = methods.probes(d)
    rows = [*d, *probes.values()]
    y, jac, masks = methods._simulate(model, rows, 4)
    osc = (
        methods.cycle if model["protocol"] == methods.cycles.VERSION else methods.cubic
    )
    p = np.array([model["parameters"][k] for k in osc.NAMES])
    widths = osc.HIGH - osc.LOW
    open_set = masks["open"]
    active = open_set & ~masks["face"]
    signs = np.where(active, np.where(p - osc.LOW < osc.HIGH - p, 1, -1), 0)
    training = [m[:, open_set] for m in jac[: len(d)]]
    records = {}
    for idx, key in enumerate(probes):
        b = jac[len(d) + idx][:, open_set]
        gain, vec = inward(training, b, signs[open_set])
        records[key] = (gain, vec, idx)
    name = max(
        (k for k in probes if k.startswith("held_")), key=lambda k: records[k][0]
    )
    g, vec, idx = records[name]
    step = np.zeros_like(p)
    step[open_set] = vec * widths[open_set]
    max_step = np.divide(
        np.where(step > 0, osc.HIGH - p, p - osc.LOW),
        abs(step),
        out=np.full_like(p, np.inf),
        where=step != 0,
    )
    size = min(1e-5, 0.5 * max_step.min())
    if not size > 0:
        raise ValueError("Infeasible probe step")
    changed = p + size * step
    if not np.all((changed >= osc.LOW) & (changed <= osc.HIGH)):
        raise ValueError("Outward step")
    yp = _replay(model, rows, changed)
    rms = np.array([methods._rms(z - w) for z, w in zip(yp, y, strict=True)])
    actual = methods._rms(rms[: len(d)])
    return {
        "gains": {k: v[0] for k, v in records.items()},
        "active": {k: int(t) for k, t in zip(osc.NAMES, signs, strict=True) if t},
        "check": {
            "probe": name,
            "linear_gain": g,
            "size": float(size),
            "actual_fit_rms": actual,
            "actual_gain": float(rms[len(d) + idx] / actual),
        },
    }


def run(paths, first, second, root):
    if any(
        root.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(root.resolve())
        for p in [*paths, first, second]
    ):
        raise ValueError("Use a separate output directory")
    a, folds = frozen(first)
    b, other = frozen(second)
    if folds != other or sorted(folds) != sorted(p.name for p in paths):
        raise ValueError("Mismatched fitting designs")

    def code():
        return implementation() | {
            "direction": content_hash(Path(__file__).read_text())
        }

    with _lock(root):
        before = code()
        pin = locks.pin(
            root, {"parents": [m["artifact_sha256"] for m in (a, b)]}, before
        )
        outputs = {}
        for path in sorted(paths):
            n = path.name
            outputs[n] = {}
            for key, fold in sorted(folds[n].items()):
                requests = [inputs(r) for r in parents.complement(path, fold)[1]]
                pair = {}
                for label, folder, bank in (("first", first, a), ("second", second, b)):
                    model = load_model(folder, bank, n, key, fold)
                    parent = content_hash([pin, n, key, label, requests])
                    pair[label] = locks.stage(
                        root / n / key,
                        label,
                        parent,
                        lambda m=model, r=requests: check(m, r),
                    )
                outputs[n][key] = pair
        if code() != before:
            raise ValueError("Changing audit")
        return sealed_write(root / "faces.json", {"pin": pin, "records": outputs})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ["first", "second", "root"]:
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("public", type=Path, nargs="+")
    options = parser.parse_args()
    print(
        run(options.public, options.first, options.second, options.root)[
            "artifact_sha256"
        ]
    )
