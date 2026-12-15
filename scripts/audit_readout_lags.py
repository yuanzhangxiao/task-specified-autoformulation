"""Post-hoc event-cap exclusions on the protected training grid. No refitting."""

from __future__ import annotations

import argparse
import hashlib
from functools import partial
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from autoformalism.research.terminal_diagnostic import _relaxation
from scripts import run_protected_readout as pilot

s, f, ext = pilot.s, pilot.f, pilot.ext
BUFFER = 2e-8


def _mixture(a: np.ndarray, y: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """Suggest simplex weights from small Gram matrices. Never trust this score."""
    n, width = y.shape
    gram = a.transpose(0, 2, 1) @ a / width
    cross = np.einsum("ijk,ij->ik", a, y) / width
    constant = np.mean(y**2, axis=1) - limits

    def objective(w):
        matrix = np.einsum("i,ijk->jk", w, gram)
        x = np.linalg.lstsq(matrix, w @ cross, rcond=None)[0]
        gaps = constant + (gram @ x - 2 * cross) @ x
        return -w @ gaps, -gaps

    result = minimize(
        objective,
        np.full(n, 1 / n),
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints={
            "type": "eq",
            "fun": lambda w: w.sum() - 1,
            "jac": lambda w: np.ones(n),
        },
        options={"maxiter": 80, "ftol": 1e-11},
    )
    return result.x


def witness(a: np.ndarray, y: np.ndarray, caps: np.ndarray) -> dict | None:
    """Bound min_x max_i(MSE_i(x)-cap_i) below by a checked weighted relaxation.

    Inputs are training-SD scaled with shape (event, post-initial time, gain)
    and (event, post-initial time). Drop all coefficient, order and floor
    constraints. A failed or inconclusive bound leaves this lag unknown.
    """
    if (
        a.ndim != 3
        or y.shape != a.shape[:2]
        or not min(a.shape)
        or caps.shape != (len(a),)
        or np.any(caps < 0)
        or not all(np.isfinite(v).all() for v in (a, y, caps))
    ):
        raise ValueError("Invalid event design or caps")
    limits = caps + pilot.policy.TOLERANCE
    n = len(a)

    def check(kind, weights):
        if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
            return None
        w = weights / weights.sum()
        active = w > 0
        # _relaxation returns the mean square over the supplied rows.
        scales = np.sqrt(w[active] * active.sum())[:, None]
        matrix = (a[active] * scales[:, :, None]).reshape(-1, a.shape[2])
        target = (y[active] * scales).ravel()
        try:
            _, lower = _relaxation(matrix, target)
        except (ArithmeticError, np.linalg.LinAlgError):
            return None
        gap = lower - float(w @ limits)
        if gap > BUFFER:
            return {"kind": kind, "weights": w.tolist(), "lower": lower, "gap": gap}
        return None

    uniform = check("uniform", np.ones(n))
    if uniform:
        return uniform
    for unit in np.eye(n):
        single = check("single", unit)
        if single:
            return single
    try:
        return check("mixture", _mixture(a, y, limits))
    except (ArithmeticError, np.linalg.LinAlgError):
        return None


def _check_saved(points: list, saved: float | None) -> dict:
    """Classify the grid independently, then cross-check the saved feasible lag."""
    excluded = [p for p in points if p.get("kind")]
    unknown = [p["tau"] for p in points if not p.get("kind")]
    if saved is not None:
        if saved not in unknown:
            raise ValueError("Missing or excluded saved lag")
        unknown.remove(saved)
    return {"excluded": excluded, "unknown": unknown, "saved_tau": saved}


def _audit(case, shot, table, budget, reference, candidates, start):
    (e, params, extra, total), ctx, *_ = s.branch(case, shot)
    initial, grid, scales = ext._panel(e, ctx, table)
    ids = [r.trajectory_id for r in e.rows]
    caps = pilot.policy.tighten(ids, total, budget, "protected")
    observed = e.obs[e.names.index(ctx.target)].reshape(len(ids), -1)
    sd = e.scales[ctx.target]
    terms = {k: v["terms"] for k, v in candidates.items()}
    terms["reference"] = pilot.policy._terms(reference)
    atoms = {k: ext.compile_terms(v, tuple(sorted(scales))) for k, v in terms.items()}
    points = {k: [] for k in terms}
    for tau, data in s.d._simulations(e, ctx, params, extra, grid, initial):
        signals = {"H": data[s.d.LAG]} | {k: data[k] / v for k, v in scales.items()}
        offset = data[ctx.offset][: observed.size].reshape(observed.shape)
        y = (observed[:, 1:] - offset[:, 1:]) / sd
        for key, support in atoms.items():
            cols = [
                t.values(signals)[: observed.size].reshape(observed.shape)
                for t in support
            ]
            design = np.stack([np.ones_like(offset), *cols], axis=-1)[:, 1:, :] / sd
            points[key].append({"tau": tau} | (witness(design, y, caps) or {}))
    saved = {k: v["starts"][start].get("tau") for k, v in candidates.items()}
    saved["reference"] = table["ordered"][reference]["tau"]
    return {
        "ids": ids,
        "caps": caps.tolist(),
        "candidates": {k: _check_saved(p, saved[k]) for k, p in points.items()},
    }


def run(root: Path, deterministic_only: bool = False) -> dict:
    """Authenticate the protected source and checkpoint one simulation per start."""
    stem = "deterministic" if deterministic_only else "summary"
    plan = f.sealed_read(root / "plan.json")
    shared = f.sealed_read(root / "policy.json")
    result = f.sealed_read(root / f"{stem}.json")
    source = shared["artifact_sha256"]
    if not deterministic_only:
        inference = f.sealed_read(root / "inference.json")
        if inference["policy"] != source:
            raise ValueError("Different inference source")
        source = inference["artifact_sha256"]
    if (
        shared["code"] != pilot._code()
        or shared["plan"] != plan["artifact_sha256"]
        or result["experiment"] != source
        or result["decision_mode"] != "protected"
        or plan["screen"] != pilot.intake.SCREEN
        or plan["summary"] != pilot.intake.SUMMARY
        or plan["code"]["readout_protection.py"]
        != hashlib.sha256(Path(pilot.policy.__file__).read_bytes()).hexdigest()
    ):
        raise ValueError("Different fitting inputs or implementation")
    cases, shots, parents, tables, _ = pilot.intake.source()
    directory = root / f"lag-audit-{stem}"
    identity = {
        "result": result["artifact_sha256"],
        "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "buffer": BUFFER,
        "cap_tolerance": pilot.policy.TOLERANCE,
    }
    with f._lock(directory):
        rows = {}
        for name, parent in result["parents"].items():
            if "abstained" in parent:
                continue
            reference = parents[name]["common"]
            candidates = parent["protected"]["candidates"]
            for start, table in zip(
                f.STARTS, s.screens(tables, name, "common"), strict=True
            ):
                label = f"{name}-{start}"
                budget = pilot.policy.limits(
                    reference["starts"][start], pilot.policy.doses(cases[name][0][2])
                )
                if budget != plan["parents"][name]["limits"][start]:
                    raise ValueError("Changed event limits")
                rows[label] = f.checkpoint(
                    directory,
                    label,
                    f.content_hash([identity, label]),
                    partial(
                        _audit,
                        cases[name],
                        shots[name][start],
                        table,
                        budget,
                        reference["key"],
                        candidates,
                        start,
                    ),
                )
        return f.sealed_write(directory / "audit.json", identity | {"rows": rows})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=pilot.intake.ROOT)
    cli.add_argument("--deterministic-only", action="store_true")
    args = cli.parse_args()
    result = run(args.root, args.deterministic_only)
    for label, row in result["rows"].items():
        print(
            label,
            "excluded / unknown / saved",
            {
                k: (len(v["excluded"]), len(v["unknown"]), v["saved_tau"])
                for k, v in row["candidates"].items()
            },
        )
    print(result["artifact_sha256"])
