"""Post-lock diagnosis of affine hidden initializations using public designs only.

The frozen forecasts are never scored or changed here. Exact arithmetic checks
which directions were invisible in training. Continuous linear extrapolation
sizes are numerical sensitivity calculations in declared normalized coordinates.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash

from . import blind, challenge, final_transfer, locks, minimax, release
from .flow_terms import Atom


def training_kernel(w: np.ndarray) -> tuple[tuple[int, ...], ...]:
    """Integer basis for the null space of the measured training design."""
    if w.ndim != 2 or min(w.shape) < 1 or not np.isfinite(w).all():
        raise ValueError("Invalid measured starts")
    return tuple(minimax._kernel(w.T))


def invisible(kernel: tuple, scales: np.ndarray, row: np.ndarray) -> tuple[bool, float]:
    """Exact row-span test, then length of projection after positive rescaling."""
    if (
        row.shape != scales.shape
        or row.ndim != 1
        or not np.isfinite(row).all()
        or not np.isfinite(scales).all()
        or not (scales > 0).all()
    ):
        raise ValueError("Expected one finite design row and positive scales")
    if all(
        not sum(minimax.number(v) * a for v, a in zip(row, b, strict=True))
        for b in kernel
    ):
        return False, 0.0
    # If measured signals are divided by s, invisible coefficients multiply by s.
    mat = np.asarray([[v / max(map(abs, b)) for v in b] for b in kernel]) * scales
    vectors, s, _ = np.linalg.svd(mat.T, full_matrices=False)
    if s[-1] <= np.finfo(float).eps * max(mat.shape) * s[0]:
        raise ArithmeticError("Numerical kernel is ill-conditioned")
    return True, float(np.linalg.norm(vectors.T @ (row / scales)))


def dynamics(model: dict):
    """Homogeneous matrix of an affine continuous export in normalized units."""
    equations = model["equations"]
    labels = [eq["output"] for eq in equations]
    terms = [
        (i, j, Atom.parse(t["atom"]), t)
        for i, eq in enumerate(equations)
        for j, t in enumerate(eq["terms"])
    ]
    if any(a.modulated or a.transform not in ("one", "linear") for _, _, a, _ in terms):
        return None
    n = len(labels)
    A = np.zeros((n + sum(a.depth for _, _, a, _ in terms),) * 2)
    hidden = []
    for i, j, a, term in terms:
        name = a.names[0] if a.names else None
        src = labels.index(name) if name in labels else None
        for k in range(a.depth):
            dest = n + len(hidden)
            rate = term["seed"][0]
            if src is not None:
                A[dest, src] += rate
            A[dest, dest] -= rate
            hidden.append((f"af_{labels[i]}_{j}_{k}", name if not k else None))
            src = dest
        if src is not None:
            A[i, src] += term["gain"]
    return A, hidden


def separation(
    model: dict, event: dict, variance: np.ndarray, radius: float, constants: dict
) -> dict:
    """Maximum normalized disagreement for unit Frobenius coefficient change."""
    labels = [eq["output"] for eq in model["equations"]]
    n = len(labels)
    d = dynamics(model)
    if d is None:
        return {"status": "nonlinear"}
    A, hidden = d
    if not hidden:
        return {"status": "no_latent"}
    if np.any(variance <= 0) or not np.isfinite(variance).all():
        return {"status": "zero_or_unknown_scale"}
    info = model["settings"]
    scales = np.array([info["scale"][k] for k in labels])
    t = np.asarray(event["time"], float)
    J = scales[None, :, None] * np.stack(
        [expm(A * ((u - t[0]) / info["duration"]))[:n, n:] for u in t]
    )
    S = (J / np.sqrt(len(t) * n * variance)[None, :, None]).reshape(-1, len(hidden))
    m = float((radius * np.linalg.norm(S, ord=2)) ** 2)
    examples = []
    for i, (key, src) in enumerate(hidden):
        if src not in labels or src not in constants:
            continue
        shift = (event["initial"][src] - constants[src]) / info["scale"][src]
        delta = J[:, :, i] * shift
        peak = np.unravel_index(np.argmax(np.abs(delta)), delta.shape)
        gap = float(np.linalg.norm(S[:, i] * shift) ** 2)
        examples.append(
            {
                "hidden": key,
                "driver": src,
                "reference": constants[src],
                "normalized_shift": shift,
                "peak_gap": float(np.abs(delta[peak])),
                "peak_target": labels[peak[1]],
                "peak_time": float(t[peak[0]]),
                "signed_initial_slope_gap": (
                    scales * A[:n, n + i] * shift / info["duration"]
                ).tolist(),
                "forecast_separation": gap,
                "two_world_lower_bound": gap / 4,
                "physical_effect": delta.tolist(),
            }
        )
    return {
        "status": "affine",
        "hidden": len(hidden),
        "unit_squared_radius": m,
        "examples": examples,
    }


def linked(rows: list[dict]) -> list[dict]:
    """Exact proportional inputs. Equal paths remain distinct scientific claims."""
    out = []
    names = sorted(rows[0]["inputs"])
    for i, u in enumerate(names):
        for v in names[i + 1 :]:
            X = np.asarray(
                [
                    [a, b]
                    for r in rows
                    for a, b in zip(r["inputs"][u], r["inputs"][v], strict=True)
                ],
                float,
            )
            if np.all(X[:, 0] == 0) or np.all(X[:, 1] == 0):
                continue
            j = int(np.flatnonzero(X[:, 0])[0])
            ratio = minimax.number(X[j, 1]) / minimax.number(X[j, 0])
            if all(minimax.number(a) * ratio == minimax.number(b) for a, b in X):
                out.append({"first": u, "second": v, "multiplier": str(ratio)})
    return out


def audit(export: dict, rows: list[dict], designs: dict) -> dict:
    labels = sorted(rows[0]["targets"])
    W = np.array([[1, *[r["targets"][k][0] for k in labels]] for r in rows], float)
    constants = {
        k: W[0, j] for j, k in enumerate(labels, 1) if np.all(W[:, j] == W[0, j])
    }
    kernel = training_kernel(W)
    model = (
        export["payload"]["choice"]["model"]
        if export["route"] != "abstain" and export["engine"] == "continuous"
        else None
    )
    scales = np.array(
        [1, *[model["settings"]["scale"][k] if model else 1.0 for k in labels]]
    )
    result = {}
    if model:
        variances = np.array(
            [
                np.var([v for r in rows for v in r["targets"][eq["output"]]])
                for eq in model["equations"]
            ]
        )
    for key, event in designs.items():
        if event.keys() != {"initial", "time", "inputs", "auxiliaries", "covariates"}:
            raise ValueError("Only exogenous signals and starts are allowed")
        point = np.array([1, *[event["initial"][k] for k in labels]], float)
        outside, length = invisible(kernel, scales, point)
        diag = (
            separation(model, event, variances, length, constants)
            if model
            else {"status": "abstained_or_other_engine"}
        )
        result[key] = {"outside_start_span": outside, "diagnostic": diag}
    return {
        "rank": len(labels) + 1 - len(kernel),
        "features": ["intercept", *labels],
        "constant_starts": constants,
        "linked_inputs": linked(rows),
        "events": result,
    }


def run(root: Path, source: Path, folder: Path) -> dict:
    """Require the original sealed decision, submission and input files."""
    with _lock(root):
        plan = sealed_read(source / "plan.json")
        decision = sealed_read(source / "locked.json")
        submit = sealed_read(source / "receipt.json")
        digest = plan["config"]["protocol"]
        cases = challenge.protocol(folder, digest)
        if (
            plan["code"] != final_transfer.identity()
            or decision["plan"] != plan["artifact_sha256"]
            or submit["lock"] != decision["artifact_sha256"]
            or submit["sha256"] != blind.digest(source / "predictions.json")
            or cases.keys() != decision["decisions"].keys()
        ):
            raise ValueError("Unbound decisions or submission")
        code = locks.revision("start_audit")
        pin = locks.pin(
            root, {"protocol": digest, "receipt": submit["artifact_sha256"]}, code
        )
        rows = {}
        for name, info in sorted(cases.items()):
            choice = decision["decisions"][name]
            export = sealed_read(source / name / "export.json")
            if choice["decision"] != export["artifact_sha256"]:
                raise ValueError("Different model")
            _, train = release.packet(blind._packet(folder, name, info))
            designs = challenge._inputs(folder, name, info, choice)
            rows[name] = locks.stage(
                root,
                name,
                content_hash([pin, name]),
                lambda e=export, t=train, d=designs: audit(e, t, d),
            )
        if code != locks.revision("start_audit"):
            raise ValueError("Audit changed")
        return sealed_write(
            root / "summary.json",
            {
                "plan": pin,
                "rows": rows,
                "scope": "Retrospective design-only. No substitute forecasts.",
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "challenge"):
        cli.add_argument("--" + name, required=True, type=Path)
    args = cli.parse_args()
    print(run(args.root, args.source, args.challenge)["artifact_sha256"])
