"""Numerical replay of a proposed graph. A curve cannot grant scientific admission."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import (
    candidate_fitting,
    discovery_checks,
    integrated_forecast,
    integrated_roster,
)
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts.graph_release import release


def input_closure(c: dict, spec: dict, rows: list[dict]) -> tuple[dict, list[str]]:
    """Include used, declared constants in the supplied names for the old checker.

    Only if an RHS misses the name check, and every missing symbol is both
    declared fixed and observed as a scalar in every fitting record. The
    solver continues to receive the original covariates and time series.
    """
    edges = spec["graph"]["sources"]
    known = set(edges) | set(c["external_inputs"]) | set(c["auxiliaries"]) | {"t"}
    unknown = set().union(*map(set, edges.values())) - known
    if not unknown:
        return c, []
    if (
        not rows
        or not unknown <= set(c.get("fixed_covariates", []))
        or any(
            not unknown <= r["covariates"].keys()
            or any(
                type(r["covariates"][k]) not in (int, float)
                or not math.isfinite(r["covariates"][k])
                for k in unknown
            )
            for r in rows
        )
    ):
        raise ValueError("Unverified RHS source")
    added = sorted(unknown)
    return c | {"auxiliaries": c["auxiliaries"] + added}, added


def first(work: Path, frozen: dict) -> tuple[Path, dict]:
    """Trace the exact refusal to a previously sealed first-stage choice."""
    path = work / "study/basis/public/fit/base"
    middle = sealed_read(path / "export.json")
    start = sealed_read(path / "first/export.json")
    if (
        middle["artifact_sha256"] != frozen["base"]["digest"]
        or middle["first"]["receipt"] != start["artifact_sha256"]
        or middle["public"] != frozen["public"]
        or start["public"] != frozen["public"]
        or not release._verified(start["choice"])
    ):
        raise ValueError("Inconsistent source graph")
    return path / "first" / start["engine"] / "fit", start


def roster(base: Path, signed: bool, c: dict) -> tuple[list, Path]:
    """Locate the old graph list. Check that the actual contract agrees."""
    root = base if signed else base / "joint"
    entry = sealed_read(root / "intake.json")
    if entry["contract"] != c:
        raise ValueError("Changed contract during diagnostic replay")
    roster = sealed_read(root / "roster.json")["result"]
    for m, info in zip(roster["candidates"], roster["provenance"], strict=True):
        if content_hash(m) != info["spec_sha256"] or integrated_roster.forbidden_uses(
            c, m
        ):
            raise ValueError("Stale or prohibited graph")
    return roster["candidates"], root


def stored(root: Path, label: str, signed: bool) -> list[tuple[str, dict]]:
    """Include first and continued fits, even if no terminal was confirmed."""
    if signed:
        paths = [root / label / "primary.json", root / label / "retry.json"]
    else:
        paths = [
            root / "fits" / (label + ".json"),
            root / "recovery" / (label + ".json"),
        ]
    out = []
    for i, path in enumerate(paths):
        if i and not path.exists():
            continue
        result = sealed_read(path)["result"]
        if i and not signed:
            for field in ("result", "declined_result"):
                if result.get(field):
                    out.append((field, result[field]))
        else:
            out.append(("retry" if i else "primary", result))
    return out


def endpoints(
    contract: dict, spec: dict, rows: list[dict], stage: dict
) -> tuple[list, list]:
    """Return the selected numerical terminal and the unconfirmed starts separately."""
    digest = content_hash([{"required_inputs": [], **contract}, spec, rows])
    if (
        stage["input_sha256"] != digest
        or stage["protocol"] != candidate_fitting.PROTOCOL
        or integrated_roster.forbidden_uses(contract, spec)
    ):
        raise ValueError("Different training data, candidate, or forbidden edge")
    kept = []
    if stage["fit"]:
        integrated_forecast._verify(contract, spec, stage["fit"])
        kept.append((stage["fit"]["parameters"], stage["fit"]["rk4_substeps"]))
    raw = [
        (a["parameters"], a["steps"])
        for a in stage["attempts"]
        if a.get("parameters") is not None
    ]
    return kept, raw


def domain_issues(curves: list[dict], domains: dict) -> list[str]:
    """Label finite violations without clipping or removing a single sample."""
    errors = []
    for name, domain in domains.items():
        low = min(min(y[name]) for y in curves)
        if (domain == "positive" and low <= 0) or (domain == "nonnegative" and low < 0):
            errors.append(f"{name} outside {domain} domain")
    return sorted(errors)


def _grid(model: dict, parsed: list, steps: int) -> list[dict]:
    spec = model["spec"]
    names = sorted(model["scales"])
    m = solver._Rollout(spec["graph"], spec["formula"], names, steps)
    traces = m.run(
        [m.record(r) for r in parsed], [model["parameters"][k] for k in m.parameters]
    )
    return [dict(zip(names, y.tolist(), strict=True)) for y, _ in traces]


def replay(model: dict, rows: list[dict], *, refine: bool) -> tuple[list[dict], dict]:
    """Use two RK4 grids. Refinement changes no fitted parameter."""
    parsed = solver._rows(rows, "train")
    spec = model["spec"]
    solver.validate_formula(spec["graph"], spec["formula"])
    if (
        model["parameters"].keys() != spec["formula"]["parameters"].keys()
        or any(not math.isfinite(v) for v in model["parameters"].values())
        or model["scales"].keys() != parsed[0].targets.keys()
        or any(not math.isfinite(x) or x <= 0 for x in model["scales"].values())
    ):
        raise ValueError("Invalid numerical graph")
    steps = model["steps"]
    solver.replay_grid(steps)
    low = None
    gap = None
    while True:
        try:
            if low is None:
                low = _grid(model, parsed, steps)
            high = _grid(model, parsed, 2 * steps)
            gap = max(
                float(np.max(np.abs(np.subtract(a[k], b[k]))) / scale)
                for a, b in zip(low, high, strict=True)
                for k, scale in model["scales"].items()
            )
            if gap <= 0.01 or not refine or steps >= 64:
                break
            low = high
        except ArithmeticError:
            if not refine or steps >= 64:
                raise
            low = None
        steps *= 2
    warnings = domain_issues(high, model["domains"])
    if gap > 0.01:
        warnings.append("time step accuracy unconfirmed")
    return high, {"steps": steps, "grid_gap": gap, "warnings": warnings}


def assess(model: dict, rows: list[dict]) -> dict:
    """Score all post-initial observations in the fitting subset."""
    try:
        curves, stats = replay(model, rows, refine=True)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            loss, targets = discovery_checks.error(
                [
                    {"predicted": y, "observed": r["targets"]}
                    for r, y in zip(rows, curves, strict=True)
                ],
                model["scales"],
            )
        return stats | {"nmse": loss, "per_target": targets}
    except ArithmeticError as exc:
        return {"nmse": None, "error": str(exc)}


def predict(model: dict, event: dict) -> tuple[dict, dict]:
    """Forecast in open loop with a numerical warning if needed."""
    row = {k: event[k] for k in ("time", "inputs", "auxiliaries", "covariates")}
    row["targets"] = {n: [x] * len(row["time"]) for n, x in event["initial"].items()}
    row["trajectory_id"] = "train_forecast"
    [curve], diagnostics = replay(model, [row], refine=True)
    return curve, diagnostics
