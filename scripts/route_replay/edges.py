"""Describe fitted *parent* state-rate derivatives, independently of selection.

Differentiate the trusted analytical field after substituting the fitted
constants. The measured trajectories are never used as regressors. Only the
start and forcing of each archived training schedule enter the simulation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import casadi as ca
import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.integrated_forecast import inputs
from autoformalism.research.trajectory_function_fitting import replay_grid
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import numeric
from scripts.forecast_all import graph as recovery
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks, release
from scripts.orion_unified import payload
from scripts.shape_screen import flow, kernels, typed

from . import api, study

SCOPE = (
    "Partial of the rate of target with respect to source, holding the other "
    "states and forcings fixed. Signs use the fitted coordinates at simulation "
    "knots. Weak one-sided signs require at least one nonzero sample. "
    "An active edge need not be important, globally signed, identifiable, "
    "or an observed causal effect. Hidden signs depend on orientation."
)


class Unsupported(ValueError):
    """No reliable partial under the requested coordinate interpretation."""


def _symbols(law: flow.Law) -> tuple:
    """Accept only untransformed measured states and named forcing columns."""
    n, m = law.core.size1_in(0), law.core.size1_in(1)
    z = ca.SX.sym("level", n + m)
    states = law.levels[:n]
    positions = [*range(n), *range(len(law.levels) - m, len(law.levels))]
    keys = [law.levels[i] for i in positions]
    f, g, values = law.core(
        z[:n], z[n:], ca.SX(law.point), ca.SX.zeros(law.core.size1_in(3))
    )
    if any(not ca.is_equal(values[p], z[i]) for i, p in enumerate(positions)):
        raise Unsupported("Unverified state or signal scales")
    if any(
        k not in states or not ca.is_equal(g[i], z[states.index(k)])
        for i, k in enumerate(law.targets)
    ):
        raise Unsupported("Non-identity measured readout")
    return z, ca.simplify(f), keys, positions


def _smooth(z, field) -> bool:
    """Do not silently report a branch subgradient as a classical derivative."""
    reject = {
        "FABS",
        "ABS",
        "SIGN",
        "FMIN",
        "FMAX",
        "IF_ELSE_ZERO",
        "LT",
        "LE",
        "EQ",
        "NE",
        "FLOOR",
        "CEIL",
        "FMOD",
        "REMAINDER",
        "COPYSIGN",
    }
    codes = {getattr(ca, "OP_" + k) for k in reject if hasattr(ca, "OP_" + k)}
    fn = ca.Function("branch_check", [z], [field])
    return not any(fn.instruction_id(i) in codes for i in range(fn.n_instructions()))


def _differences(z, field, points: np.ndarray, jac: np.ndarray) -> float:
    """Cross-check all partials by symmetric differences in their own coordinates."""
    rate = ca.Function("rate", [z], [field])
    eps = np.finfo(float).eps
    maximum = 0.0
    for j in range(points.shape[0]):
        left, right = points.copy(), points.copy()
        h = np.cbrt(eps) * np.maximum(1.0, abs(points[j]))
        right[j] += h
        left[j] -= h
        hi, lo = np.asarray(rate(right)), np.asarray(rate(left))
        delta = right[j] - left[j]
        observed = (hi - lo) / delta
        error = abs(observed - jac[:, j])
        tolerance = 1e-6 * abs(jac[:, j]) + 128 * eps * (1 + abs(lo) + abs(hi)) / delta
        if not np.isfinite(error).all() or np.any(error > tolerance):
            raise Unsupported("Unresolved finite-difference check")
        maximum = max(maximum, float(np.max(error)))
    return maximum


def derivatives(z, field, points: np.ndarray, labels: list[str]) -> dict:
    """One entry per state-rate and independent level, including sampled zeros."""
    m, n = z.numel(), field.numel()
    x = np.asarray(points, dtype=float)
    if (
        x.ndim != 2
        or x.shape[0] != m
        or not x.shape[1]
        or not np.isfinite(x).all()
        or not n <= m == len(labels) == len(set(labels))
    ):
        raise ValueError("Invalid evaluation grid or ambiguous labels")
    if not _smooth(z, field):
        raise Unsupported("Nonsmooth or conditional state-rate expression")
    jac = ca.simplify(ca.jacobian(field, z))
    data = ca.Function("partials", [z], [ca.vec(jac.T)])
    numeric_jac = np.asarray(data(x)).reshape(n, m, x.shape[1])
    if not np.isfinite(numeric_jac).all():
        raise Unsupported("Undefined analytical derivatives")
    discrepancy = _differences(z, field, x, numeric_jac)
    out = []
    for i, target in enumerate(labels[:n]):
        for j, source in enumerate(labels):
            values = numeric_jac[i, j]
            lo, hi = float(values.min()), float(values.max())
            sign = (
                "mixed" if lo < 0 < hi else "-" if lo < 0 else "+" if hi > 0 else "zero"
            )
            out.append(
                {
                    "source": source,
                    "target": target,
                    "sign": sign,
                    "active": sign != "zero",
                    "min": lo,
                    "max": hi,
                    "symbolic_zero": bool(jac[i, j].is_zero()),
                    "positive_samples": int((values > 0).sum()),
                    "negative_samples": int((values < 0).sum()),
                }
            )
    return {
        "edges": out,
        "samples": x.shape[1],
        "max_fd_error": discrepancy,
        "constant_jacobian": not ca.depends_on(jac, z),
    }


def describe(
    law: flow.Law, names: dict, schedules: list[dict], expected: list[dict], steps: int
) -> dict:
    """Re-integrate at the issued resolution and verify the full measured replay."""
    z, f, keys, positions = _symbols(law)
    n = f.numel()
    hidden = [k for k in keys[:n] if k not in law.targets]
    if set(hidden) & set(names.values()) or set(hidden) & names.keys():
        raise Unsupported("Ambiguous hidden coordinate name")
    labels = [names.get(k, k) for k in keys]
    if (
        not set(law.targets) <= names.keys()
        or not set(keys[n:]) <= names.keys() | {"t"}
        or len(set(labels)) != len(labels)
    ):
        raise Unsupported("Unbound or colliding public coordinate")
    if len(schedules) != len(expected) or len(law.schedules) != len(schedules):
        raise ValueError("Incorrect trajectory inventory")
    for design, card in zip(schedules, law.schedules, strict=True):
        signals = (
            design["inputs"]
            | design["auxiliaries"]
            | design["covariates"]
            | {"t": design["time"]}
        )
        if any(
            not np.all(card.signals[:, j] == signals[k]) for j, k in enumerate(keys[n:])
        ):
            raise Unsupported("Forcing values transformed")
    replay = numeric.Engine(law, steps)()
    observed = np.concatenate(
        [np.asarray([q[k] for k in law.targets]).T for q in expected]
    )
    if (
        observed.shape != replay.y.shape
        or not np.isfinite(observed).all()
        or not np.allclose(observed, replay.y, rtol=1e-8, atol=1e-10)
    ):
        raise ValueError("Compiled parent cannot replay the supplied fitting curves")
    points = replay.levels[:, positions].T
    return derivatives(z, f, points, labels) | {
        "latent": hidden,
        "targets": [names[k] for k in law.targets],
        "signals": labels[n:],
        "states": labels[:n],
        "rk4_substeps": steps,
        "replay_max_error": float(np.max(abs(observed - replay.y))),
    }


def resolution(record: dict, designs: list[dict], predictions: list[dict]) -> int:
    """The exported setting is the coarse step count. Replay returns the fine grid."""
    base = record["equations"].get("rk4_substeps")
    if type(base) is not int or "variables" not in record["equations"]:
        raise Unsupported("No supported typed rate/step definition")
    if record["method"] in payload.RECOVERED:
        levels = set()
        for q, prior in zip(designs, predictions, strict=True):
            curve, info = recovery.predict(record["model"], q)
            if info["warnings"] or content_hash(curve) != content_hash(prior):
                raise ValueError("Different recovered trajectory or mesh")
            levels.add(info["steps"])
        if len(levels) != 1:
            raise Unsupported("Event-varying refinement requires separate rate audits")
        base = levels.pop()
    return replay_grid(base)[-1]


def _one(parent: dict, rows: list[dict]) -> dict:
    record = parent["record"]
    designs = list(map(inputs, rows))
    if (
        parent["kind"] != "equation"
        or len(rows) != len(parent["events"])
        or any(
            meta["fallback"]
            or meta["design"] != content_hash(design)
            or meta["model"] != record[ids.DIGEST]
            for meta, design in zip(parent["events"], designs, strict=True)
        )
    ):
        raise ValueError("Not a single pre-revision equation on fitting events")
    try:
        steps = resolution(record, designs, parent["predicted"])
        law = kernels.load(record, designs)
        result = describe(law, parent["names"], designs, parent["predicted"], steps)
        return {"status": "checked", "model": record[ids.DIGEST], **result}
    except Unsupported as e:
        return {
            "status": "unresolved",
            "model": record[ids.DIGEST],
            "reason": str(e),
            "edges": [],
            "latent": None,
        }


def identity() -> dict:
    return {
        "source": api.identity()
        | {
            p.name: ids.sha(p)
            for p in (
                Path(__file__),
                Path(numeric.__file__),
                Path(kernels.__file__),
                Path(typed.__file__),
                Path(flow.__file__),
                Path(study.__file__),
                Path(recovery.__file__),
                Path(payload.__file__),
            )
        },
        "casadi": ca.__version__,
        "numpy": np.__version__,
    }


def audit(root: Path, pilot: Path, expected: str) -> dict:
    """No forecast or scoring directory is an input to this check."""
    base = root / "parents"
    manifest = ids.read(base / "manifest.json", expected)
    code = identity()
    directory = root / "edge-audit"
    with _lock(directory):
        pin = locks.pin(directory, {"parent_manifest": expected}, code)
        entries, excluded = {}, {}
        for k, spec in manifest["tasks"].items():
            study.safe(k)
            if spec["kind"] != "equation":
                excluded[k] = {"parent": spec["parent"], "reason": spec["kind"]}
                continue
            parent = api.load_parent(base / k, spec["parent"])
            packet = pilot / "tasks" / k / "fit/compiled/packet"
            text, rows = release.packet(packet)
            if parent["public"] != content_hash([text, rows]):
                raise ValueError("Unrelated training data")
            key = content_hash([pin, spec["parent"]])
            result = locks.stage(
                directory, key, key, lambda p=parent, r=rows: _one(p, r)
            )
            entries[k] = {"parent": spec["parent"], **result}
        if code != identity() or manifest != ids.read(base / "manifest.json", expected):
            raise ValueError("Different parents or implementation")
        return ids.write(
            root / "edges.json",
            {
                "plan": pin,
                "parents": expected,
                "scope": SCOPE,
                "tasks": entries,
                "excluded": excluded,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--pilot", type=Path, required=True)
    cli.add_argument("--expected", required=True)
    out = audit(**vars(cli.parse_args()))
    print(
        out[ids.DIGEST],
        sum(item["status"] == "checked" for item in out["tasks"].values()),
    )
