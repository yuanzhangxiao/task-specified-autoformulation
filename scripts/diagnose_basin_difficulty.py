"""Retrospective development diagnostic. Never enters construction or selection.

Deliberately remove upstream transfer from the coupled problem, refit every
isolated-store alternative to coupled training depths, freeze the least-bad
control, then compare it with existing training-selected development forecasts.
"""

from __future__ import annotations

import argparse
import hashlib
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import common_admission as gates
from autoformalism.research import discovery_checks, isolated_store, role_constraints
from autoformalism.staged_topology import content_hash
from scripts import run_automatic_construction as base
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/basin-difficulty-20261213-v1")
REFERENCE = Path("output/role-constraints-20261213/scores.json")
DEPTH = "h_down"
CONDITIONS = ("coupled", "independent")
NOISES = ("noise0", "noise1")


def _packet(condition: str, noise: str) -> Path:
    return base.PUBLIC / f"phase_c_detention_{condition}_{noise}_v1"


def _schedule(rows: list[dict]) -> str:
    """Match IDs, times, both inflows, every survey field and starting depth."""
    return content_hash(
        [r | {"targets": {DEPTH: r["targets"][DEPTH][0]}} for r in rows]
    )


def _matched(split: str) -> dict:
    data = {
        condition: {
            noise: base.events(_packet(condition, noise), split) for noise in NOISES
        }
        for condition in CONDITIONS
    }
    if (
        len({_schedule(rows) for levels in data.values() for rows in levels.values()})
        != 1
    ):
        raise ValueError("Development schedules or initial conditions differ")
    return data


def _sd(rows: list[dict]) -> float:
    return float(np.std(np.concatenate([r["targets"][DEPTH] for r in rows])))


def _errors(residuals: list[np.ndarray], sd: float) -> dict:
    """Use equal event weights and the relevant task's pooled training SD."""
    mse = float(np.mean([np.mean(np.square(r)) for r in residuals]))
    return {"rmse_mm": 1000 * mse**0.5, "nmse": mse / sd**2}


def local_bound(rows: list[dict], sd: float) -> dict:
    """Clean data only. Zero outlet maximizes attainable local volume at every knot."""
    excesses, curves = [], []
    for row in rows:
        q = np.asarray(row["inputs"]["inflow_down"])
        h = np.asarray(row["targets"][DEPTH])
        gain = (
            np.diff(row["time"])
            * (q[1:] + q[:-1])
            / (2 * row["covariates"]["area_down"])
        )
        ceiling = h[0] + np.cumsum(gain)
        excess = np.maximum(0, h[1:] - ceiling)
        excesses.append(excess)
        curves.append(
            {
                "trajectory_id": row["trajectory_id"],
                "time": row["time"],
                "observed_m": h.tolist(),
                "ceiling_m": [float(h[0]), *ceiling.tolist()],
                "exceedances": int(np.count_nonzero(excess)),
                "largest_gap_m": float(np.max(excess)),
            }
        )
    return {
        "lower_bound": _errors(excesses, sd),
        "events": len(rows),
        "events_exceeding": sum(c["exceedances"] > 0 for c in curves),
        "exceedances": sum(c["exceedances"] for c in curves),
        "points": sum(map(len, excesses)),
        "curves": curves,
    }


def _fit(spec: dict, rows: list[dict], contract: dict) -> dict:
    fit = base.fit_formula(spec["graph"], spec["formula"], rows, **base.BUDGET)
    if (
        fit["status"] != "fitted"
        or fit.pop("seconds") >= base.BUDGET["wall_seconds"]
        or fit["starts_attempted"] != base.BUDGET["starts"]
    ):
        raise RuntimeError("Incomplete isolated-store optimization")
    result = gates.replay(spec, fit, rows, "train", contract)
    if result["reasons"] or result["nmse"] is None or not np.isfinite(result["nmse"]):
        raise ValueError("Invalid isolated-store replay")
    return {"spec": spec, "fit": fit, "training_nmse": result["nmse"]}


def freeze(root: Path) -> dict:
    """Choose from all six controls on coupled training events only."""
    data = _matched("train")
    plan = {
        "description": "Misspecified no-transfer control. Ineligible for coupled task.",
        "rule": "Lowest post-initial training NMSE, then parameter count, then family",
        "training_limit": discovery_checks.MEAN_LIMIT,
        "training": content_hash(data),
        "budget": base.BUDGET,
        "runtime": _runtime(),
        "sources": _source_identity(),
        "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    choices = {}
    for noise, rows in data["coupled"].items():
        # Borrow the disconnected task's role restrictions, never its fitted values.
        prompt = (_packet("independent", noise) / "proposer_prompt.txt").read_text()
        _, contract = role_constraints.interpret(prompt, rows)
        cases = isolated_store.generate(contract, rows, 24)["shortlist"]
        if len(cases) != 6 or len({case["spec"]["family"] for case in cases}) != 6:
            raise ValueError("Expected all six distinct isolated outlet models")
        fits = {}
        for case in cases:
            spec = case["spec"]
            family = spec["family"]
            fits[family] = checkpoint(
                root,
                f"{noise}-{family}",
                content_hash([plan, noise, contract, spec]),
                partial(_fit, spec, rows, contract),
            )
        winner = min(
            fits,
            key=lambda k: (
                fits[k]["training_nmse"],
                len(fits[k]["fit"]["parameters"]),
                k,
            ),
        )
        choices[noise] = {
            "contract": contract,
            "selection": winner,
            "fits": fits,
            "below_training_limit": sum(
                f["training_nmse"] <= discovery_checks.MEAN_LIMIT for f in fits.values()
            ),
        }
    return sealed_write(root / "frozen.json", {"plan": plan, "choices": choices})


def _score(rows: list[dict], result: dict, sd: float) -> dict:
    """Cross-check observed curves, scoring convention and raw depth errors."""
    errors = []
    for r, curve in zip(rows, result["curves"], strict=True):
        if (
            any(r[k] != curve[k] for k in ("trajectory_id", "time"))
            or curve["observed"] != r["targets"]
        ):
            raise ValueError("Forecast observations differ")
        errors.append(np.subtract(curve["predicted"][DEPTH], r["targets"][DEPTH])[1:])
    metrics = _errors(errors, sd)
    if result["reasons"] or not np.isclose(
        metrics["nmse"], result["nmse"], rtol=1e-10, atol=1e-14
    ):
        raise ValueError("Unverified development forecast or inconsistent NMSE")
    return metrics | {"curves": result["curves"]}


def run(root: Path, reference: Path = REFERENCE) -> dict:
    """Read development curves only after both independent selections are sealed."""
    with _lock(root):
        frozen = freeze(root)
        train, val = _matched("train"), _matched("val")
        if content_hash(train) != frozen["plan"]["training"]:
            raise ValueError("Training events changed")
        archive = sealed_read(reference)
        reports = {}
        for condition in CONDITIONS:
            sd = {n: _sd(train[condition][n]) for n in NOISES}
            paired = zip(
                val[condition]["noise0"], val[condition]["noise1"], strict=True
            )
            noise_errors = [
                np.subtract(a["targets"][DEPTH], b["targets"][DEPTH])[1:]
                for a, b in paired
            ]
            out = reports[condition] = {
                "training_sd_m": sd,
                "validation_noise_reference": _errors(noise_errors, sd["noise1"]),
                "clean_local_bound": {
                    split: local_bound(data[condition]["noise0"], sd["noise0"])
                    for split, data in (("train", train), ("val", val))
                },
            }
            for noise, rows in val[condition].items():
                key = _packet(condition, noise).name
                item = archive["tasks"]["basin" if key == base.TASKS["basin"] else key]
                if not item["verified"] or item["validation"] != content_hash(rows):
                    raise ValueError(
                        "Mismatched reference task or development observations"
                    )
                out[noise] = {
                    "leader": item["leader"],
                    "reference": _score(rows, item["result"], sd[noise]),
                }
                if condition == "coupled":
                    choice = frozen["choices"][noise]
                    winner = choice["fits"][choice["selection"]]
                    control = gates.replay(
                        winner["spec"], winner["fit"], rows, "val", choice["contract"]
                    )
                    out[noise]["misspecified_control"] = _score(
                        rows, control, sd[noise]
                    ) | {
                        "family": choice["selection"],
                        "training_nmse": winner["training_nmse"],
                    }
        return sealed_write(
            root / "scores.json",
            {
                "scope": "Retrospective only. No selection or award changes.",
                "bound_assumptions": (
                    "Clean observations, measured initial depth, fixed surveyed area, "
                    "linearly interpolated local inflow as sole source, "
                    "nonnegative outflow."
                ),
                "noise_reference": (
                    "Noisy versus clean observations after t0, normalized by noisy "
                    "training SD. Descriptive only."
                ),
                "schedule_hashes": {
                    "train": _schedule(train["coupled"]["noise0"]),
                    "val": _schedule(val["coupled"]["noise0"]),
                },
                "frozen": frozen["artifact_sha256"],
                "archive": archive["artifact_sha256"],
                "conditions": reports,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    scores = run(args.root, args.reference)
    for n in NOISES:
        pair = scores["conditions"]["coupled"][n]
        print(n, {k: pair[k]["nmse"] for k in ("reference", "misspecified_control")})
    print(args.root / "scores.json")
