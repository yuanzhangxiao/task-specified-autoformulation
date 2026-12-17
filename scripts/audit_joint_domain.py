"""Read-only training replay of protected endpoints on original and refined grids."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.trajectory_function_fitting import (
    _Rollout,
    _rows,
    replay_grid,
)
from autoformalism.search.topology_compatibility import CompleteTrajectory
from autoformalism.staged_topology import content_hash

# Same nonnegative-domain floor as discovery_checks. Brackets target zero.
DOMAIN_FLOOR = -1e-10


def _input(task: str, omitted: list[str]) -> tuple[str, list[dict], dict]:
    """Load training inputs lazily because the trainer shares the probe code."""
    from scripts import run_integrated_training

    return run_integrated_training._input(task, omitted)


def load_parent(
    root: Path, task: str, index: int
) -> tuple[dict, list, dict, dict, dict]:
    """Verify a full-training parent with a saved retry, including declined retries."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", task) or type(index) is not int or index < 0:
        raise ValueError("Invalid task or parent index")
    completed = sealed_read(root / "completed.json")
    plan = sealed_read(root / "plan.json")
    case = f"{task}/full"
    if task not in plan["cases"] or case not in completed["decisions"]:
        raise ValueError("No completed full-training task")
    base = root / case
    local = sealed_read(base / "plan.json")
    decision = sealed_read(base / "decision.json")
    intake = sealed_read(base / "intake.json")
    candidates = sealed_read(base / "roster.json")["result"]["candidates"]
    if index >= min(len(candidates), len(decision["branches"])):
        raise ValueError("Unknown parent index")
    key = f"p{index:02d}"
    spec = candidates[index]
    original = sealed_read(base / "fits" / f"{key}.json")["result"]
    recovery = sealed_read(base / "recovery" / f"{key}.json")["result"]
    retry = recovery.get("declined_result") or recovery["result"]
    parent = decision["branches"][index]["parent"]
    _, train, data = _input(task, [])
    contract = intake["contract"]
    if not (
        isinstance(retry, dict)
        and completed["plan"] == plan["artifact_sha256"]
        and completed["decisions"][case] == decision["artifact_sha256"]
        and decision["training_only"]
        and decision["plan"] == local["artifact_sha256"]
        and decision["intake"] == intake["artifact_sha256"]
        and data == local["input"] == plan["cases"][task]["data"]
        and parent["id"] == key
        and parent["spec_sha256"] == content_hash(spec)
        and parent["original_sha256"]
        == content_hash(original)
        == recovery["parent_sha256"]
        and parent["recovery_sha256"] == content_hash(recovery)
        and original["input_sha256"]
        == retry["input_sha256"]
        == content_hash([contract, spec, train])
    ):
        raise ValueError(
            "Training inputs or parent fits differ from completed decision"
        )
    return contract, train, spec, original, retry


def _load(root: Path) -> tuple[dict, list, list, dict]:
    """Select the original and retry terminals for the T2-hard p00 domain audit."""
    contract, train, spec, original, retry = load_parent(root, "t2-hard", 0)
    targets = [
        n for n in contract["targets"] if contract["target_domains"][n] == "nonnegative"
    ]
    if not targets:
        raise ValueError("No nonnegative target to check")
    return spec, _rows(train, "train"), targets, {"original": original, "retry": retry}


def _replay(
    model: _Rollout, row: CompleteTrajectory, parameters: dict, grid: np.ndarray
) -> np.ndarray:
    """Interpolate public forcing and preserve every knot and original initial."""
    if set(parameters) != set(model.parameters):
        raise ValueError("Unexpected endpoint parameters")
    _, (initial, forcing, _) = model.record(row)
    u = np.array([np.interp(grid, row.time, values) for values in forcing]).reshape(
        len(forcing), len(grid)
    )
    record = model._flow(len(grid)), (initial, u, np.diff(grid)[None, :])
    return model.run([record], [parameters[k] for k in model.parameters])[0][0]


def _grid(time: tuple | np.ndarray, parts: int) -> np.ndarray:
    """Split every forcing interval into equal parts."""
    interior = np.linspace(time[:-1], time[1:], parts, endpoint=False).T
    return np.r_[interior.ravel(), time[-1]]


def _minimum(grid: np.ndarray, y: np.ndarray) -> dict:
    i = int(np.argmin(y))
    return {"minimum": float(y[i]), "time": float(grid[i])}


def _crossings(grid: np.ndarray, y: np.ndarray) -> list[dict]:
    """Bracket every sampled excursion, leaving censored boundaries open."""
    bad = y < 0
    edges = np.diff(np.r_[False, bad, False].astype(int))

    def bracket(i):
        return grid[i - 1 : i + 1].tolist() if 0 < i < len(grid) else None

    return [
        {"entry": bracket(i), "exit": bracket(j)}
        for i, j in zip(
            np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
        )
    ]


def _refine(
    model: _Rollout,
    row: CompleteTrajectory,
    target: str,
    negative: np.ndarray,
    params: dict,
) -> dict:
    """Retain the full rollout, refining around the negative samples."""
    t = np.asarray(row.time)
    left = max(0, int(t.searchsorted(negative[0])) - 1)
    right = min(len(t) - 1, int(t.searchsorted(negative[-1], side="right")))
    local = []
    for parts in (256, 4096):
        grid = np.unique(np.r_[_grid(t, 16), _grid(t[left : right + 1], parts)])
        values = _replay(model, row, params, grid)[model.targets.index(target)]
        local.append(
            _minimum(grid, values)
            | {
                "parts_per_interval": parts,
                "negative_brackets": _crossings(grid, values),
            }
        )
    return {
        "trajectory": row.trajectory_id,
        "target": target,
        "refined_window": [float(t[left]), float(t[right])],
        "local_refinement": local,
        "minimum_change": local[-1]["minimum"] - local[-2]["minimum"],
    }


def _audit_attempt(
    spec: dict, rows: list[CompleteTrajectory], targets: list[str], attempt: dict
) -> dict:
    """Compare original knots and intersample minima without changing parameters."""
    params = attempt["parameters"]
    if params != attempt["terminal"]:
        raise ValueError("Protected terminal differs from retained endpoint")

    checks = []
    grids = [(s, 1) for s in replay_grid(attempt["steps"])] + [(2, 4), (2, 16)]
    for steps, parts in grids:
        solver = _Rollout(spec["graph"], spec["formula"], targets, steps)
        minima = {}
        violations = []
        for row in rows:
            grid = _grid(row.time, parts)
            y = _replay(solver, row, params, grid)
            for target, values in zip(targets, y, strict=True):
                point = _minimum(grid, values) | {"trajectory": row.trajectory_id}
                if target not in minima or point["minimum"] < minima[target]["minimum"]:
                    minima[target] = point
                if point["minimum"] < DOMAIN_FLOOR:
                    violations.append((row, target, grid[values < 0]))
        checks.append(
            {
                "substeps": steps,
                "parts_per_interval": parts,
                "targets": minima,
                "negative_events": [[r.trajectory_id, n] for r, n, _ in violations],
            }
        )
    # Locally refine violations found on the final whole-event grid.
    details = [
        _refine(solver, row, target, negative, params)
        for row, target, negative in violations
    ]
    return {
        "start": attempt["start"],
        "parameters_sha256": content_hash(params),
        "replay_reasons": attempt["replay_reasons"],
        "grids": checks,
        "violations": details,
    }


def audit(root: Path) -> dict:
    """Inspect both starts at both stages of the sealed p00 training run."""
    spec, rows, targets, fits = _load(root)
    result = {}
    for name, fit in fits.items():
        attempts = [a for a in fit["attempts"] if a["stage"] == "protected"]
        if not attempts or sorted(a["start"] for a in attempts) != list(
            range(len(fit["starts"]))
        ):
            raise ValueError(f"Missing or duplicate protected endpoint in {name}")
        result[name] = [_audit_attempt(spec, rows, targets, a) for a in attempts]
    return {
        "case": "t2-hard/full/p00",
        "training_events": len(rows),
        "scope": "Numerical check only. Unsampled violations remain possible.",
        "domain_floor": DOMAIN_FLOOR,
        "endpoints": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(json.dumps(audit(parser.parse_args().root), indent=2, allow_nan=False))
