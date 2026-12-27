"""Public fitting interface. Preserve all forcing knots, including unmeasured ones."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.research.formal_task import Task
from scripts.feedback_paths import fit, integrate
from scripts.feedback_paths.public import Brief

FILES = {"observation.json", "train.json", "task.json", "proposer_prompt.txt"}


@dataclass(frozen=True)
class Training:
    brief: Brief
    rows: list[dict]
    data: integrate.Data
    measured: np.ndarray
    noisy: bool

    @classmethod
    def prepare(cls, b: Brief, rows: list[dict], *, noisy=False) -> Training:
        """Only starting and nomination procedures see interpolated observations."""
        if not rows or len({r["trajectory_id"] for r in rows}) != len(rows):
            raise ValueError("Missing or duplicate training events")
        masks, full = [], []
        for r in rows:
            t = np.asarray(r["time"], dtype=float)
            mask = np.asarray(r.get("observed", [True] * len(t)))
            if (
                t.ndim != 1
                or len(t) < 2
                or not np.isfinite(t).all()
                or not np.all(np.diff(t) > 0)
                or mask.dtype != np.bool_
                or mask.shape != t.shape
                or not (mask[0] and mask[-1])
            ):
                raise ValueError("Unusable sampling mask or clock")
            if set(r["targets"]) != set(b.task.names("targets")) or any(
                len(v) != mask.sum() for v in r["targets"].values()
            ):
                raise ValueError("Measurements do not match roles or mask")
            targets = {
                k: np.interp(t, t[mask], v).tolist() for k, v in r["targets"].items()
            }
            full.append(
                {k: v for k, v in r.items() if k != "observed"} | {"targets": targets}
            )
            masks.append(mask[1:])
        data = integrate.Data.prepare(b, full)
        measured = np.concatenate(masks)
        if not measured.all():
            sd = {
                k: float(np.std(np.concatenate([r["targets"][k] for r in rows])))
                for k in b.task.names("targets")
            }
            info = data.info | {"sd": sd}
            mesh = integrate.Mesh.build(b, info, [integrate.inputs(r) for r in full])
            data = replace(data, info=info, mesh=mesh)
        return cls(b, full, data, measured, noisy)

    def loss(self, x: np.ndarray) -> dict:
        """Weight events equally. Scale by measured training SD, excluding no starts."""
        d = self.data
        if x.shape != d.reference.shape or not np.isfinite(x).all():
            raise ValueError("Invalid rollout dimensions or values")
        cuts = d.mesh.batch.sizes.cumsum()[:-1]
        parts = np.split((x - d.reference) * d.mesh.weight[:, None], cuts, axis=1)
        masks = np.split(self.measured, cuts)
        errors = np.array(
            [np.mean(p[:, m] ** 2, axis=1) for p, m in zip(parts, masks, strict=True)]
        )
        return {
            "loss": float(errors.mean()),
            "per_target": errors.mean(axis=0).tolist(),
            "per_event": errors.mean(axis=1).tolist(),
        }


def receive(folder: Path) -> Training:
    """Fit input accepts the four sealed public objects and no design labels."""
    if (
        folder.is_symlink()
        or {p.name for p in folder.iterdir()} != FILES
        or any(p.is_symlink() or not p.is_file() for p in folder.iterdir())
    ):
        raise ValueError("Expected a public packet")
    prompt = (folder / "proposer_prompt.txt").read_text()
    task, law, split = [
        read_seal(folder / f"{name}.json") for name in ("task", "observation", "train")
    ]
    key = "packet_" + content_sha256([prompt, task, law, split])[:16]
    if (
        folder.name != key
        or split["name"] != "train"
        or split["fingerprint"] != content_sha256(split["rows"])
    ):
        raise ValueError("Unrecognized training packet")
    sparse = "representation" in split
    if sparse and split["representation"] != "sparse-targets-1":
        raise ValueError("Unknown sampling design")
    b = Brief(prompt, Task.model_validate(task))
    rows = []
    for r in split["rows"]:
        if sparse != ("observed" in r):
            raise ValueError("Missing or extra mask")
        rows.append(
            {
                k: v
                for k, v in r.items()
                if k not in ("fixed_covariates", "external_inputs")
            }
            | {"inputs": r["external_inputs"], "covariates": r["fixed_covariates"]}
        )
    return Training.prepare(b, rows, noisy=law["post_start_errors"] != "none")


def sparse_fit(t: Training, model, start: int) -> dict:
    """Slice simulator output and tangents at readings. Keep starts and budgets."""
    # Basic indexing avoids changing the memory order of sensitivity matrices
    # on the dense reference run.
    d, m = t.data, slice(None) if t.measured.all() else t.measured
    f = integrate.Field.build(t.brief, model)
    p, low, high = fit.initialize(f, d, start)
    sim = integrate.Integrator(f, d.mesh, integrate.TRAIN, tangent=True)
    local = fit.Objective(f, d, integrate.local_kernel(sim, d), fit.LOCAL)
    point = local.solve(p, low, high)

    def observed(theta):
        values, jac = sim.run(theta)
        return values[:, m], jac[:, m, :]

    measured = replace(d, reference=d.reference[:, m], prior=d.prior[:, m])
    rollout = fit.Objective(f, measured, observed, fit.LIMIT - local.best.calls)
    rollout.solve(point, low, high)
    work = {
        "local": local.best.calls,
        "rollout": rollout.best.calls,
        "unstable": local.best.bad + rollout.best.bad,
        "audits": 0,
    }
    theta = rollout.best.theta
    if theta is None:
        return {"work": work, "issues": ["no stable domain-respecting trial"]}
    # Acceptance checks still include the entire grid, including between measurements.
    x, audit = fit.check(f, d.mesh, theta)
    work["audits"] = 2
    result = {"work": work, "theta": theta.tolist(), **audit}
    if audit["issues"]:
        return result
    edges = fit.edge_profile(f, d.mesh, x, theta)
    active = {(e["source"], e["target"]) for e in edges if e["active"]}
    result.update(issues=fit.missing(t.brief, model.z, active), edges=edges)
    return result | t.loss(x[: len(t.brief.y)])
