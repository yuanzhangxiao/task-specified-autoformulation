"""Compare fit-saving stopping rules under a separate bound on forecast NMSE."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.search import accuracy_constrained_stopping as certification
from scripts import bound_synthetic_forecast_nmse as support
from scripts import decision_calibration_tasks as simulator
from scripts.construction_functions import file_hash

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "output/accuracy-constrained-stopping-20261129"
CONFIG = PROJECT / "configs/accuracy_constrained_stopping_v1.json"
FAMILIES = ("simple", "extended")


def pack(rows: list[dict]) -> np.ndarray:
    """Keep a compact replay row, including separate selection and forecast fields."""
    data = np.empty((len(rows), 7), dtype="<f8")
    for i, row in enumerate(rows):
        data[i, 0] = row["context"] == "wide"
        for j, name in enumerate(FAMILIES):
            fit = row["fits"][name]
            ok = fit["check"] == "open"
            if ok != (fit["fit"] != "failed"):
                raise ValueError("An open synthetic interval must support a fit")
            data[i, 1 + j] = ok
            data[i, 3 + j] = fit["selection"]
            data[i, 5 + j] = fit["loss"]
    return data


def batch(root: Path, plan: dict, split: str, start: int) -> tuple[np.ndarray, str]:
    """Save simulated observations atomically and verify the source on resume."""
    d = plan["design"]
    size = min(d["batch_size"], d["counts"][split] - start)
    seed = d["split_seeds"][split] + start // d["batch_size"]
    path = root / split / f"batch-{start:06}.npy"
    receipt = path.with_suffix(".json")
    key = {
        "plan": plan["artifact_sha256"],
        "split": split,
        "start": start,
        "n": size,
        "seed": seed,
    }
    if receipt.exists():
        frozen = sealed_read(receipt)
        if key != frozen["key"] or file_hash(path) != frozen["data"]:
            raise ValueError(f"Different synthetic batch: {path}")
        array = np.load(path, allow_pickle=False)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        array = pack(simulator.generate(seed, size))
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            np.save(temp, array, allow_pickle=False)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, path)
        frozen = sealed_write(receipt, {"key": key, "data": file_hash(path)})
    if array.shape != (size, 7) or array.dtype != np.dtype("<f8"):
        raise ValueError("Synthetic batch format differs")
    return array, frozen["artifact_sha256"]


def selection_bin(score: np.ndarray, d: dict) -> np.ndarray:
    return np.searchsorted(d["selection_score_edges"], score, side="left")


def develop(data: np.ndarray, d: dict) -> list[dict]:
    """Learn the forecast benefit of buying a second fit in each observed stratum."""
    both = (data[:, 1] == 1) & (data[:, 2] == 1)
    bins = selection_bin(data[:, 4], d)
    # If both are fitted, the reference always selects the smaller selection NMSE.
    # A tie selects the simple family, as in the original exhaustive policy.
    second_loss = np.where(data[:, 3] <= data[:, 4], data[:, 5], data[:, 6])
    gain = data[:, 6] - second_loss
    cells = []
    for wide in (False, True):
        for index in range(len(d["selection_score_edges"]) + 1):
            keep = both & (data[:, 0] == wide) & (bins == index)
            n = int(np.sum(keep))
            cells.append(
                {
                    "context": "wide" if wide else "narrow",
                    "bin": index,
                    "n": n,
                    "mean_gain": float(gain[keep].mean()) if n else None,
                }
            )
    return cells


def stop_masks(
    wide: np.ndarray, first_score: np.ndarray, cells: list[dict], d: dict
) -> dict[str, np.ndarray]:
    """Choose whether to stop using only the design and the first fit's score."""
    bins = selection_bin(first_score, d)
    gain = np.full(len(first_score), np.inf)
    for cell in cells:
        if cell["n"] >= d["minimum_development_tasks_per_cell"]:
            mask = (wide == (cell["context"] == "wide")) & (bins == cell["bin"])
            gain[mask] = cell["mean_gain"]
    out = {name: gain <= cutoff for name, cutoff in d["gain_cutoffs"].items()}
    out["score_001"] = first_score <= d["comparators"]["score_001"]
    out["first_survivor"] = np.ones(len(first_score), dtype=bool)
    out[d["reference"]] = np.zeros(len(first_score), dtype=bool)
    return out


def decide(evidence: np.ndarray, cells: list[dict], d: dict) -> dict[str, tuple]:
    """Replay paid screens and inspect the second score only after buying its fit."""
    wide, left, right, score_left, score_right = evidence.T
    both = (left == 1) & (right == 1)
    # -1 means no return, 0 means simple, and 1 means extended.
    first = np.where(right, 1, np.where(left, 0, -1)).astype(np.int8)
    out = {}
    for name, stop in stop_masks(wide, score_right, cells, d).items():
        buy = both & ~stop
        chosen = first.copy()
        chosen[buy] = (score_right[buy] < score_left[buy]).astype(np.int8)
        fits = ((first >= 0).astype(np.int8) + buy).astype(np.int8)
        out[name] = (chosen, fits)
    return out


def choice_digest(index: np.ndarray, fits: np.ndarray) -> str:
    """Bind the chosen model and fit count for every ordered task."""
    return hashlib.sha256(np.column_stack((index, fits)).tobytes()).hexdigest()


def score(payoffs: np.ndarray, index: np.ndarray, cap: float) -> np.ndarray:
    """Evaluate the frozen model choices on the task's previously withheld events."""
    out = np.full(len(index), np.nan)
    ok = index >= 0
    out[ok] = payoffs[ok, index[ok]]
    if not np.all(np.isfinite(out[ok]) & (out[ok] >= 0) & (out[ok] <= cap)):
        raise ValueError("Returned forecast loss violates the registered raw bounds")
    return out


def evaluate(root: Path, plan: dict, policies: dict, split: str) -> tuple:
    """Checkpoint every batch of model choices before assigning forecast outcomes."""
    d = plan["design"]
    n = d["counts"][split]
    risks, counts = {}, {}
    design = np.empty(n, dtype=bool)
    seals = []
    for start in range(0, n, d["batch_size"]):
        data, batch_id = batch(root, plan, split, start)
        sl = slice(start, start + len(data))
        answers = decide(data[:, :5], policies["cells"], d)
        frozen = sealed_write(
            root / split / f"choices-{start:06}.json",
            {
                "batch": batch_id,
                "policy": policies["artifact_sha256"],
                "actions": {
                    name: choice_digest(*answer) for name, answer in answers.items()
                },
            },
        )
        seals.append(frozen["artifact_sha256"])
        design[sl] = data[:, 0]
        for name, (chosen, fits) in answers.items():
            if name not in risks:
                risks[name] = np.empty(n)
                counts[name] = np.empty(n, dtype=np.int8)
            risks[name][sl] = score(data[:, 5:], chosen, d["raw_nmse_limit_for_proof"])
            counts[name][sl] = fits
    return risks, counts, design, seals


def audit(risks: dict, fits: dict, wide: np.ndarray, ref: str) -> dict:
    """Measure raw forecast differences and fit counts on matched tasks."""

    def metrics(name: str, group: np.ndarray) -> dict:
        returned = group & np.isfinite(risks[ref])
        if not np.array_equal(np.isfinite(risks[name]), np.isfinite(risks[ref])):
            raise ValueError("Return condition differs from reference")
        base, used = int(fits[ref][group].sum()), int(fits[name][group].sum())
        return {
            "tasks": int(group.sum()),
            "returned": int(returned.sum()),
            "fits": used,
            "mean_nmse": float(risks[name][returned].mean())
            if returned.any()
            else None,
            "mean_excess_nmse": float(
                (risks[name][returned] - risks[ref][returned]).mean()
            )
            if returned.any()
            else None,
            "fits_saved": base - used,
            "percent_fits_saved": 100 * (base - used) / base if base else None,
        }

    all_tasks = np.ones(len(wide), dtype=bool)
    return {
        name: {
            **metrics(name, all_tasks),
            "wide": metrics(name, wide),
            "narrow": metrics(name, ~wide),
        }
        for name in risks
    }


def run(root: Path, design: dict) -> dict:
    """Freeze the design and bounds, calibrate, and then score the audit."""
    root.mkdir(parents=True, exist_ok=True)
    with _lock(root):
        if (
            design["first_when_both_open"] != "extended"
            or design["reference"] != "fit_all"
            or any(n <= 0 for n in design["counts"].values())
            or design["batch_size"] < 1
        ):
            raise ValueError("Unsupported experiment design")
        seeds = [
            seed + i
            for s, seed in design["split_seeds"].items()
            for i in range((design["counts"][s] - 1) // design["batch_size"] + 1)
        ]
        if len(set(seeds)) != len(seeds):
            raise ValueError("Synthetic task streams overlap")
        plan = sealed_write(
            root / "plan.json",
            {
                "design": design,
                "source": {
                    Path(f).name: file_hash(Path(f))
                    for f in (
                        __file__,
                        simulator.__file__,
                        certification.__file__,
                        support.__file__,
                    )
                },
            },
        )
        proof = sealed_write(
            root / "nmse-support.json",
            {"plan": plan["artifact_sha256"], **support.certify()},
        )
        if proof["raw_nmse_limit"] != design["raw_nmse_limit_for_proof"]:
            raise ValueError("Unproved forecast NMSE envelope")
        batches = [
            batch(root, plan, "development", start)
            for start in range(0, design["counts"]["development"], design["batch_size"])
        ]
        policies = sealed_write(
            root / "policies.json",
            {
                "plan": plan["artifact_sha256"],
                "development": [digest for _, digest in batches],
                "cells": develop(np.concatenate([data for data, _ in batches]), design),
            },
        )
        risks, fits, _, seals = evaluate(root, plan, policies, "calibration")
        gate = certification.certify_fit_savings(
            task_ids=[
                f"calibration-{i}" for i in range(design["counts"]["calibration"])
            ],
            losses=risks,
            fits=fits,
            reference=design["reference"],
            margins=design["margins"],
            loss_cap=proof["raw_nmse_limit"],
            fit_cap=2,
            delta=1 - design["confidence"],
            independent_calibration=True,
        )
        calibration = sealed_write(
            root / "calibration.json",
            {
                "policy": policies["artifact_sha256"],
                "proof": proof["artifact_sha256"],
                "choices": seals,
                "gate": gate,
            },
        )
        offline_fits = {
            "development": sum(int(a[:, 1:3].sum()) for a, _ in batches),
            "calibration": int(fits[design["reference"]].sum()),
        }
        del risks, fits
        risks, fits, wide, seals = evaluate(root, plan, policies, "audit")
        return sealed_write(
            root / "summary.json",
            {
                "plan": plan["artifact_sha256"],
                "policies": policies["artifact_sha256"],
                "calibration": calibration["artifact_sha256"],
                "reference": design["reference"],
                "primary_margin": design["primary_margin"],
                "gate": gate,
                "offline_qualified_fits": {
                    **offline_fits,
                    "audit": int(fits[design["reference"]].sum()),
                },
                "audit_choices": seals,
                "audit": audit(risks, fits, wide, design["reference"]),
                "official_benchmark_test_used": False,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    result = run(args.root, json.loads(CONFIG.read_text()))
    print(
        json.dumps(
            {
                "plan": result["plan"],
                "result": result["artifact_sha256"],
                "selections": result["gate"]["selections"],
            },
            indent=2,
        )
    )
