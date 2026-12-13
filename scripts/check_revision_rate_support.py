"""Probe the fitted fast rates without reoptimizing or selecting any parameters."""

from __future__ import annotations

import hashlib
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.revision_rate_coordinates import identify
from autoformalism.staged_topology import content_hash
from scripts import assess_adaptive_revision as audit
from scripts import run_adaptive_revision as runner
from scripts.run_public_cstr_discovery import checkpoint


def probe(obj, parameters: dict, steps: int) -> dict:
    """Compare a doubled rate with and without preserving all input gain ratios."""
    e = obj.engine
    rate = identify(obj)
    x = e.vector(parameters)
    k = rate.value(x)
    paired = rate.change(x, 2 * k)
    single = x.copy()
    single[rate.index] = paired[rate.index]
    models = [
        solver._Rollout(e.graph, e.formula, e.names, n)
        for n in solver.replay_grid(steps)
    ]
    grids = [[model.record(r) for r in e.rows] for model in models]
    result = {}
    args = {"fitted": x, "rate_only": single, "rate_and_gains": paired}
    for name, z in args.items():
        raw = [m.run(g, z) for m, g in zip(models, grids, strict=True)]
        coarse, fine = (np.concatenate([y for y, _ in rows], axis=1) for rows in raw)
        if name == "fitted":
            base = fine
        gap = float(np.max(np.abs(coarse - fine) / e.scale[:, None]))
        residual = obj.residual((fine - e.obs) / e.scale[:, None], True)
        change = (fine - base)[obj.channel]
        result[name] = {
            "rate": rate.value(z),
            "loss": float(residual @ residual / e.obs.size),
            "grid_gap": gap,
            "sampled_domain": all(e._admissible(rows) for rows in raw),
            "target_rmse_change": float(np.sqrt(np.mean(change**2))),
            "target_max_change": float(np.max(np.abs(change))),
        }
    return result


def run() -> dict:
    """Use only the training winner of the adaptive arm after sealing all fits."""
    source = runner.ROOT
    root = source / "rate-support"
    with _lock(root):
        cohort, _, _ = runner.intake()
        plan = sealed_read(source / "assessment-plan.json")
        frozen = sealed_read(source / "frozen.json")
        if (
            frozen["plan"] != plan["artifact_sha256"]
            or plan["code"] != audit.identity()
            or frozen["fits"].keys() != cohort.keys()
        ):
            raise ValueError("Different assessment")
        fits = runner.support._fits(source, frozen["artifact_sha256"])
        check = sealed_write(
            root / "plan.json",
            {
                "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "source": frozen["artifact_sha256"],
                "steps": 64,
            },
        )
        cases = {}
        for key, (inputs, _) in cohort.items():
            if not fits[key]["reviews"]["adaptive"]["both_responses_stable"]:
                raise ValueError("Unqualified adaptive fit")
            params = fits[key]["arms"]["adaptive"]["fit"]["parameters"]
            obj = runner.search.prepare(*inputs, runner.search.SETTINGS["seed"])
            cases[key] = checkpoint(
                root / "cases",
                key,
                content_hash([check, key]),
                partial(probe, obj, params, check["steps"]),
            )
        return sealed_write(
            root / "summary.json", {"plan": check["artifact_sha256"], "cases": cases}
        )


if __name__ == "__main__":
    print(run()["artifact_sha256"])
