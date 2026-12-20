"""Control for overly narrow coefficient domains on a fixed signed feedback ODE."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release
from scripts.orion_grouped import cold

from . import edits, flow, optimize, predict, train

POLICIES = ("face", "all_signed")
STEPS = 3
CAP = 360
TOL = 1e-5


def faces(p: np.ndarray, lo: np.ndarray, hi: np.ndarray, policy: str) -> np.ndarray:
    """Only signed coefficients without a physical state-domain restriction."""
    n = edits.base.NAMES
    if (
        policy not in POLICIES
        or p.shape != (len(n),)
        or not np.isfinite([p, lo, hi]).all()
        or np.any((p < lo) | (p > hi))
    ):
        raise ValueError("Bad domain or coefficient point")
    keep = np.array([k not in ("activation0", "follower0") for k in n])
    signed = (lo == -hi) & keep & (hi > 0)
    active = np.minimum(hi - p, p - lo) <= (hi - lo) * TOL
    return np.flatnonzero(signed & (active if policy == "face" else True))


def solve(
    panel: optimize.Panel,
    p: np.ndarray,
    fixed: bool,
    lo: np.ndarray,
    hi: np.ndarray,
    cap: int,
) -> dict:
    """Follow the current local branch with an enlarged box on the same ODE."""
    idx = optimize.live(p, fixed)
    sim = flow.Flow(panel.grid, ())
    best = p.copy()
    loss = np.inf
    jac = None
    calls = 0
    bad = 0

    def residual(reduced):
        nonlocal calls, best, loss, jac, bad
        calls += 1
        trial = p.copy()
        trial[idx] = reduced
        try:
            z = sim.evaluate(trial)
        except (ArithmeticError, ValueError):
            bad += 1
            jac = np.zeros((len(panel.y), len(idx)))
            return np.full(len(panel.y), 1e10)
        err = panel.grid.w * (z[:, 0] - panel.y)
        jac = panel.grid.w[:, None] * z[:, 1 + idx]
        cost = float(err @ err)
        if cost < loss:
            loss = cost
            best = trial
        return err

    if cap < 1:
        raise ValueError("No budget")
    try:
        exitcode = least_squares(
            residual,
            p[idx],
            jac=lambda _: jac,
            bounds=(lo[idx], hi[idx]),
            x_scale="jac",
            max_nfev=cap,
            ftol=1e-9,
        ).message
    except (ArithmeticError, np.linalg.LinAlgError) as err:
        exitcode = type(err).__name__
    try:
        audit = panel.audit((), best)
    except (ArithmeticError, ValueError) as err:
        audit = {"failure": str(err)}
    return {
        "point": best.tolist(),
        "calls": calls,
        "numerical_rejections": bad,
        "termination": str(exitcode),
        "audit": audit,
    }


def _inspect(data, p):
    scores = []
    for e in data:
        y, gap = predict.integrate(e, (), p)
        scores.append({"nmse": float(np.mean((y[1:] - e.y[1:]) ** 2)), "gap": gap})
    return {
        "nmse": float(np.mean([x["nmse"] for x in scores])),
        "max_gap": max(x["gap"] for x in scores),
    }


def run(root, tag, policy, rows, initial):
    data, fixed, p = optimize.basis(rows, initial)
    panel = optimize.Panel(data)
    audit = panel.audit((), p)
    if "failure" in audit:
        raise ValueError("Unverified original graph")
    lo, hi = edits.bounds(())
    history = []
    for i in range(STEPS):
        indexes = faces(p, lo, hi, policy)
        if not len(indexes):
            break
        lo[indexes] *= 2.0
        hi[indexes] *= 2.0
        plan = content_hash([tag, policy, p.tolist(), lo.tolist(), hi.tolist()])
        trial = locks.stage(
            root, f"{policy}-{i}", plan, partial(solve, panel, p, fixed, lo, hi, CAP)
        )
        check = trial["audit"]
        improved = (
            "failure" not in check and check["training_nmse"] < audit["training_nmse"]
        )
        history.append(
            {
                **trial,
                "retained": improved,
                "relaxed": [edits.base.NAMES[k] for k in indexes],
                "lower": lo.tolist(),
                "upper": hi.tolist(),
            }
        )
        if not improved:
            break
        p = np.array(trial["point"])
        audit = check
    final = locks.stage(
        root,
        policy + "-integration",
        content_hash([tag, history, policy]),
        partial(_inspect, data, p),
    )
    return {
        "history": history,
        "audit": audit,
        "point": p.tolist(),
        "independent": final,
    }


def experiment(root: Path, training: Path, packet: Path) -> dict:
    cold.separate(root, [training, packet])
    text, rows = release.packet(packet)
    tr, conf, _ = train.locked(training, text, rows)
    if conf["assign"] != {"full": []}:
        raise ValueError("Control requires the full training set")
    parent = sealed_read(training / "full" / "parent.json")["parent"]["model"]
    code = {
        "forecast": predict.identity(),
        "control": content_hash(Path(__file__).read_text()),
    }
    with _lock(root):
        pin = locks.pin(root, {"starting_fit": tr["artifact_sha256"]}, code)
        runs = {k: run(root, pin, k, rows, parent) for k in POLICIES}
        return sealed_write(root / "domain.json", {"plan": pin, "comparison": runs})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    answer = experiment(a.root, a.fit, a.packet)
    for k, v in answer["comparison"].items():
        print(k, v["independent"], [i["relaxed"] for i in v["history"]])


if __name__ == "__main__":
    main()
