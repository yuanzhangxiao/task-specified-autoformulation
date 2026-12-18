"""Fit the deterministic Autoformalism family on cell trajectories only."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from scripts import deg_finite_study as past
from scripts import deg_ode_family as family
from scripts import deg_ode_reference as data
from scripts import deg_simulation as sim
from scripts.deg_blood import save, sha

ROOT = data.ROOT / "revised"
PROMPT = Path("docs/DEGREGORI_ODE_PROMPT.md")
TOLERANCE = 0.15  # percentage points


@lru_cache
def cohort(split: str) -> tuple[tuple, np.ndarray]:
    """Fit and select on disjoint settings. No challenge outcomes available."""
    if split not in ("fit", "check"):
        raise ValueError("Unknown development panel")
    earlier = "train" if split == "fit" else "validation"
    cases = data.PANELS[split]
    refs = np.stack([data.read(split, c).mean(0) for c in cases])
    return (
        sim.PANELS[earlier] + cases,
        np.concatenate([past.original(earlier).mean(1), refs]),
    )


def signature() -> dict:
    """Bind all inputs that affect deterministic proposing and calibration."""
    files = [Path(__file__), PROMPT] + [
        Path(m.__file__) for m in (family, family.af, data, sim, past, family.renewal)
    ]
    for name in ("fit", "check"):
        files.extend(data.path(name, s) for s in data.PANELS[name])
    return {
        "input": {str(p.name): sha(p) for p in files},
        "previous": {s: past.ORIGINAL[s] for s in ("train", "validation")},
        "versions": {n: version(n) for n in ("numpy", "casadi", "scipy")},
        "provider": "Codex, investigator in this session, no remote call",
        "prompt": PROMPT.read_text(),
        "schema": family.Proposal.model_json_schema(),
        "formula_schema": family.af.Formula.model_json_schema(),
        "proposals": [s.model_dump() for s in family.propose()],
        "tolerance": TOLERANCE,
    }


def predict(
    spec: family.Proposal, params: dict, cases: tuple, resolution: int = 4
) -> np.ndarray:
    """Reconstruct and simulate a locked family on public scenario inputs."""
    graph, formula = family.construct(spec)
    if set(params) != set(formula["parameters"]) or any(
        not family.LIMITS[k][0] <= v <= family.LIMITS[k][2] for k, v in params.items()
    ):
        raise ValueError("Coefficient outside bounds")
    a = family.af._Rollout(graph, formula, family.TAILS, 1)
    return family.prediction(
        a, [a.record(family.row(c, resolution)) for c in cases], params
    )


def rmse(ref: np.ndarray, estimate: np.ndarray) -> float:
    """Equal weight for each age, driver threshold and intervention."""
    if ref.shape != estimate.shape or not np.isfinite(estimate).all():
        raise ValueError("Incompatible simulations")
    return float(100 * np.sqrt(np.mean((ref - estimate) ** 2)))


def fit(spec: family.Proposal) -> dict:
    """Bounded joint fit, saving each start and its convergence diagnostics."""
    folder = ROOT / f"{spec.closure}-{spec.cap}"
    graph, formula = family.construct(spec)
    save(folder / "proposal.json", {"graph": graph, "formula": formula})
    a = family.af._Rollout(graph, formula, family.TAILS, 1)
    train, target = cohort("fit")
    records = [a.record(family.row(c)) for c in train]
    low, init, high = np.array([family.LIMITS[k] for k in a.parameters]).T

    def params(x):
        return dict(zip(a.parameters, np.exp(x).tolist(), strict=True))

    def residual(x):
        try:
            p = family.prediction(a, records, params(x))
        except ArithmeticError:
            return np.full(target.size, 10.0)
        return (p - target).ravel()

    starts = [init, np.sqrt(init * low), np.sqrt(init * high)]
    results = []
    for i, start in enumerate(starts):
        path = folder / f"fit{i}.json"
        if not path.exists():
            result = least_squares(
                residual,
                np.log(start),
                bounds=(np.log(low), np.log(high)),
                max_nfev=85,
                x_scale="jac",
            )
            x = np.clip(np.exp(result.x), low, high)
            save(
                path,
                {
                    "params": dict(zip(a.parameters, x.tolist(), strict=True)),
                    "train": float(100 * np.sqrt(np.mean(result.fun**2))),
                    "n": result.nfev,
                    "converged": bool(result.success),
                },
            )
        results.append(json.loads(path.read_text()))
    winner = min(results, key=lambda r: r["train"])
    valid, target = cohort("check")
    value = predict(spec, winner["params"], valid)
    score = winner | {
        "spec": spec.model_dump(),
        "validation": rmse(target, value),
        "per_setting": {
            c.name: rmse(t, y) for c, t, y in zip(valid, target, value, strict=True)
        },
    }
    save(folder / "summary.json", score)
    print(spec, round(score["train"], 3), round(score["validation"], 3), flush=True)
    return score


def choose(fits: list[dict]) -> dict:
    """Prefer simplicity within a fixed validation error band."""
    cutoff = min(r["validation"] for r in fits) + TOLERANCE
    return min(
        (r for r in fits if r["validation"] <= cutoff),
        key=lambda r: (len(r["params"]) + r["spec"]["cap"], r["validation"]),
    )


def select(workers: int = 1) -> dict:
    """Freeze all development fits before later evaluation phases."""
    save(ROOT / "request.json", signature())
    with ProcessPoolExecutor(workers) as pool:
        fits = list(pool.map(fit, family.propose()))
    chosen = choose(fits)
    result = {
        "selected": chosen,
        "candidates": fits,
        "request": sha(ROOT / "request.json"),
    }
    save(ROOT / "locked.json", result)
    return chosen


def locked() -> dict:
    """Reverify the frozen proposal, fit and selection before reuse."""
    save(ROOT / "request.json", signature())
    path = ROOT / "locked.json"
    info = json.loads(path.read_text())
    if info["request"] != sha(ROOT / "request.json") or info["selected"] != choose(
        info["candidates"]
    ):
        raise ValueError("Invalid model lock")
    for proposal, summary in zip(family.propose(), info["candidates"], strict=True):
        folder = ROOT / f"{proposal.closure}-{proposal.cap}"
        if (
            summary["spec"] != proposal.model_dump()
            or not (folder / "summary.json").exists()
        ):
            raise ValueError("Incomplete family")
        save(folder / "summary.json", summary)
    return info["selected"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    print(select(parser.parse_args().workers))
