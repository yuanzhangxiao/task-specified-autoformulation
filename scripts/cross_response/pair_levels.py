"""Lower bounds on the cost of a repaired contrast to its two individual levels."""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import fit_protection
from autoformalism.research.input_contrast_revision import POLICY
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import audit, isolation, measure, parents, projection, strict, structure, study


def bound(matrices: np.ndarray, weights: np.ndarray) -> Fraction | None:
    """Minimize a nonnegative weighted sum over (1,z) by exact Schur elimination.

    A certificate is conditional on the recorded float matrices. The first two
    forms bound the epigraph variable. All remaining forms are <= 0 constraints.
    """
    a, w = np.asarray(matrices, float), np.asarray(weights, float)
    if (
        a.ndim != 3
        or a.shape[1] != a.shape[2]
        or a.shape[1] < 1
        or len(a) < 2
        or w.shape != (len(a),)
        or not np.isfinite(a).all()
        or not np.isfinite(w).all()
        or (w < 0).any()
        or not w[:2].any()
        or not np.array_equal(a, a.transpose(0, 2, 1))
    ):
        raise ValueError("Invalid quadratic certificate")
    terms = [(Fraction(float(wi)), m) for wi, m in zip(w, a, strict=True) if wi]
    total = Fraction(float(w[0])) + Fraction(float(w[1]))
    q = [
        [sum(b * Fraction(float(m[i, j])) for b, m in terms) for j in range(a.shape[1])]
        for i in range(a.shape[1])
    ]
    for k in reversed(range(1, len(q))):
        if q[k][k] <= 0:
            return None
        for i in range(k):
            scale = q[i][k] / q[k][k]
            for j in range(k):
                q[i][j] -= scale * q[k][j]
    return q[0][0] / total


def solve(matrices: np.ndarray) -> dict:
    """Fit a small epigraph problem and test its multipliers independently."""
    a = np.asarray(matrices, float)
    if (
        a.ndim != 3
        or len(a) < 2
        or a.shape[1] != a.shape[2]
        or not np.isfinite(a).all()
    ):
        raise ValueError("Expected finite quadratics")
    diag = np.maximum(1e-16, np.diagonal(a[:, 1:, 1:], axis1=1, axis2=2).mean(axis=0))
    scale = np.r_[1.0, 1.0 / np.sqrt(diag)]
    q = scale[None, :, None] * a * scale[None, None, :]
    epigraph = np.r_[1.0, 1.0, np.zeros(len(a) - 2)]

    def safe(v):
        x = np.r_[1.0, v[1:]]
        return v[0] * epigraph - (q @ x) @ x

    def jac(v):
        return np.column_stack([epigraph, -2 * (q @ np.r_[1.0, v[1:]])[:, 1:]])

    start = np.r_[max(a[:2, 0, 0]), np.zeros(len(scale) - 1)]
    sol = minimize(
        lambda v: (v[0], np.eye(1, len(v))[0]),
        start,
        method="SLSQP",
        jac=True,
        constraints={"type": "ineq", "fun": safe, "jac": jac},
        options={"ftol": 1e-11, "maxiter": 200},
    )
    if not np.isfinite(sol.x).all():
        raise ArithmeticError("Nonfinite epigraph solution")
    w = np.maximum(0.0, getattr(sol, "multipliers", epigraph))
    if w.shape != epigraph.shape or not np.isfinite(w).all() or not w[:2].any():
        w = epigraph
    lower = bound(a, w)
    if lower is None:
        # A small weight on other events can identify otherwise unexcited gains.
        w = w + max(w[:2]) * 1.0e-9 / len(w)
        lower = bound(a, w)
    return {
        "move": (sol.x[1:] * scale[1:]).tolist(),
        "status": int(sol.status),
        "iterations": int(sol.nit),
        "max_violation": max(0.0, float(-min(safe(sol.x)))),
        "epigraph": float(sol.x[0]),
        "multipliers": w.tolist(),
        "lower": None if lower is None else float(lower),
        "excludes": lower is not None and lower > 1,
    }


def forms(
    blocks: dict, curves: dict, ref: dict, pair: dict
) -> tuple[list[str], np.ndarray]:
    """Relax timing and use the original level and response limits on the fine grid."""
    n = pair["target"]
    limits = fit_protection.limits(ref)
    eps = fit_protection.ROUND_OFF
    events = {}
    for name, block in blocks.items():
        error = projection._offset(block, curves[name]["observed"][n])
        events[name] = projection._gram(error[1:] / ref["scales"][n])
    labels = ["on ratio", "off ratio"]
    matrices = [
        events[k] / (ref["events"][k][n] + eps) for k in [pair["on"], pair["off"]]
    ]

    def limit(label, mat, cap):
        if not cap > 0:
            raise ValueError("Invalid loss cap")
        x = mat / cap
        x[0, 0] -= 1
        labels.append(label)
        matrices.append(x)

    for name, mat in events.items():
        limit(name, mat, limits["events"][name][n] + eps)
    other = sum(v for key, v in ref["per_target"].items() if key != n)
    total = len(ref["per_target"]) * (limits["nmse"] + eps) - other
    limit(
        "mean",
        np.mean(list(events.values()), axis=0),
        min(limits["per_target"][n] + eps, total),
    )
    delta = (blocks[pair["on"]] - blocks[pair["off"]])[pair["start"] :]
    _, obs, _ = measure.changes(pair, curves)
    resid = projection._offset(delta, obs)
    limit(
        "response",
        projection._gram(resid / pair["rms"]),
        POLICY["max_relative_rmse"] ** 2,
    )
    peak = resid[int(np.argmax(np.abs(obs)))] / pair["observed"]
    limit("extremum", np.outer(peak, peak), POLICY["max_relative_peak_error"] ** 2)
    for k, p in enumerate(ref["contrasts"]["pairs"]):
        if (
            not p["informative"]
            or p["target"] != n
            or measure.key(p) == measure.key(pair)
        ):
            continue
        z = (blocks[p["on"]] - blocks[p["off"]])[p["start"] :]
        _, truth, _ = measure.changes(p, curves)
        ratio = z[int(np.argmax(np.abs(truth)))] / p["observed"]
        if p["adequate"]:
            limit(
                f"protected response {k}",
                projection._gram(projection._offset(z, truth) / p["rms"]),
                POLICY["max_relative_rmse"] ** 2,
            )
            error = ratio.copy()
            error[0] -= 1.0
            limit(
                f"protected peak {k}",
                np.outer(error, error),
                POLICY["max_relative_peak_error"] ** 2,
            )
        elif p["sign_ok"]:
            labels.append(f"sign {k}")
            matrices.append(projection._ineq(-ratio))
    a = np.asarray(matrices)
    return labels, (a + a.transpose(0, 2, 1)) * 0.5


def interior(forms: np.ndarray, move: list[float]) -> float:
    """Leave half the available segment as slack for the other constraints."""
    start = forms[:2, 0, 0]
    x = np.r_[1.0, move]
    end = (forms[:2] @ x) @ x
    if max(end) >= 1.0:
        return 1.0
    first = max(
        [0.0] + [(a - 1) / (a - b) for a, b in zip(start, end, strict=True) if a > 1]
    )
    return float((1.0 + first) / 2)


def inspect(original: dict, item: dict, rows: list[dict], pair: dict) -> dict:
    """Do not infer feasibility without a direct replay under all original criteria."""
    model = item["model"]
    n = pair["target"]
    if (
        model["spec"] != original["spec"]
        or not isolation.verify(original, model, item["audit"], n)["passed"]
    ):
        raise ValueError("Require the same protected equations")
    prior, curves = audit.baseline(original, rows)
    if measure.priorities(prior)[0] != pair:
        raise ValueError("Unmatched response")
    prior["curves"] = list(curves.values())
    events = [pair[k] for k in ("on", "off")]
    before = [prior["events"][k][n] for k in events]
    result = {"events": events, "target": n, "reference": before, "start": item["id"]}
    keys = structure.linear(model, rows, n)
    if not keys:
        return result | {"status": "no_affine_block"}
    blocks = projection.basis(model, rows, n, keys)
    labels, a = forms(blocks, curves, prior, pair)
    fit = solve(a)
    result.update(keys=keys, labels=labels, matrices=a.tolist(), optimization=fit)
    same = fit_protection.ROUND_OFF

    def levels(m):
        report, _ = audit.baseline(m, rows)
        return [report["events"][k][n] for k in events]

    def preserved(loss):
        return all(
            later <= first + same for later, first in zip(loss, before, strict=True)
        )

    initial = levels(model)
    result["initial"] = initial
    fraction = interior(a, fit["move"])
    result["fraction"] = fraction
    params = dict(model["fit"]["parameters"])
    for key, delta in zip(keys, fit["move"], strict=True):
        params[key] += fraction * delta
    candidate = structure.bind(model, model["spec"], params, model["id"] + "/both")
    review = audit.assess(candidate, rows, original, prior, pair)
    result["check"] = review
    adopted = None
    if (
        review["eligible"]
        and isolation.verify(original, candidate, review, n)["passed"]
    ):
        values = levels(candidate)
        result["trial"] = values
        if preserved(values):
            adopted = candidate
    if preserved(initial):
        result["status"] = "already_preserved"
    elif adopted is not None:
        result.update(status="replayed_alternative", model=adopted)
    elif fit["excludes"]:
        result["status"] = "excluded_in_matrix_problem"
    else:
        result["status"] = "unresolved"
    if fit["excludes"] and (adopted or preserved(initial)):
        result["status"] = "matrix_replay_disagreement"
    return result


def run(root: Path, parents_root: Path, paths: list[Path], out: Path) -> dict:
    """No read of forecast scores. Every original eligible fit is accounted for."""
    first = study.verified(root / "study", paths)
    second = strict.verified(root / "strict", paths, first)
    with _lock(out):
        stamp = locks.pin(
            out,
            {"study": first["artifact_sha256"], "exact": second["artifact_sha256"]},
            {
                "code": content_hash(Path(__file__).read_text()),
                "strict": strict.implementation(),
            },
        )
        reports = {}
        for path in sorted(paths):
            name = path.name
            for fold, spec in sorted(first["cases"][name].items()):
                extra = sealed_read(root / "strict" / name / fold / "isolated.json")
                pair = extra["primary"]
                if not pair:
                    continue
                source = sealed_read(root / "study" / name / fold / "decision.json")
                _, rows = parents.complement(path, spec)
                ex = sealed_read(parents_root / name / fold / "export.json")
                if (
                    source["parent"] != ex["artifact_sha256"]
                    or source["artifact_sha256"] != first["decisions"][name][fold]
                    or extra["artifact_sha256"] != second["results"][name][fold]
                ):
                    raise ValueError("Mismatched decisions")
                original = ex["payload"]["choice"]["model"]
                item = strict.compare(original, source, extra)["strict"]
                if not item or item["model"]["spec"] != original["spec"]:
                    detail = {"status": "no_same_graph_repair"}
                else:
                    folder = out / name / fold
                    folder.mkdir(parents=True, exist_ok=True)
                    detail = locks.stage(
                        folder,
                        "audit",
                        stamp,
                        lambda m=original, s=item, r=rows, q=pair: inspect(m, s, r, q),
                    )
                reports[name + "/" + fold] = detail
                print(
                    name,
                    fold,
                    detail["status"],
                    detail.get("optimization", {}).get("lower"),
                    flush=True,
                )
        return sealed_write(
            out / "summary.json", locks.plain({"plan": stamp, "cases": reports})
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("root", "parents", "out"):
        parser.add_argument("--" + opt, type=Path, required=True)
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    run(args.root, args.parents, args.paths, args.out)
