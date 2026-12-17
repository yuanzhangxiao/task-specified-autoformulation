"""Training-only numerical screen for target excursions between observation times."""

from __future__ import annotations

from math import isfinite

import numpy as np

from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash

PARTS = 8


def _check(contract: dict, spec: dict, fit: dict, train: list[dict]) -> list[dict]:
    # The audit CLI imports the training launcher. Defer that import until replay.
    from scripts import audit_joint_domain as audit

    rows = solver._rows(train, "train")
    for field, channels in (
        ("targets", rows[0].targets),
        ("external_inputs", rows[0].inputs),
        ("auxiliaries", rows[0].auxiliaries),
        ("fixed_covariates", rows[0].covariates),
    ):
        if field in contract and set(contract[field]) != channels.keys():
            raise ValueError("Channel roles differ from public contract")
    names = sorted(contract["targets"])
    domains = contract["target_domains"]
    if not names or any(domains[k] not in ("positive", "nonnegative") for k in names):
        raise ValueError("Unsupported target domain")
    for key in ("graph", "formula"):
        digest = f"{key}_sha256"
        if digest in fit and fit[digest] != content_hash(spec[key]):
            raise ValueError("Stale fit")
    params = fit["parameters"]
    if any(type(v) not in (int, float) or not isfinite(v) for v in params.values()):
        raise ValueError("Invalid fitted parameter")
    # Sample eight times more densely while retaining at least the fine
    # replay's integration resolution, even for fits that required a retry.
    _, fine = solver.replay_grid(fit.get("rk4_substeps", 2))
    model = solver._Rollout(
        spec["graph"], spec["formula"], names, max(2, fine // PARTS)
    )
    violations = []
    for row in rows:
        grid = audit._grid(row.time, PARTS)
        if not np.all(np.diff(grid) > 0):
            raise ValueError("Unresolvable refined time grid")
        initial = {n: (y[0],) * len(y) for n, y in row.targets.items()}
        masked = row.model_copy(update={"targets": initial})
        values = audit._replay(model, masked, params, grid)
        if values.shape != (len(names), len(grid)) or not np.isfinite(values).all():
            raise ArithmeticError("Invalid target rollout")
        for name, y in zip(names, values, strict=True):
            low = audit._minimum(grid, y)
            if low["minimum"] < audit.DOMAIN_FLOOR or (
                domains[name] == "positive" and low["minimum"] <= 0
            ):
                violations.append(
                    {
                        "reason": "target_domain",
                        "trajectory": row.trajectory_id,
                        "target": name,
                        "domain": domains[name],
                        **low,
                    }
                )
    return violations


def check(contract: dict, spec: dict, fit: dict, train: list[dict]) -> list[dict]:
    """Report sampled violations or replay failure. A clean grid is no proof."""
    try:
        return _check(contract, spec, fit, train)
    except (
        ArithmeticError,
        AttributeError,
        ImportError,
        LookupError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        return [{"reason": "domain_replay_failed", "error": type(exc).__name__}]
