"""Run the controlled diagnosis and optionally replay every locked training fold."""

from __future__ import annotations

import argparse
import json
import platform
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import (
    diagnosis_archive,
    diagnosis_controls,
    mechanism_controls,
    specification_contrast,
    specification_diagnosis,
)
from scripts.run_public_cstr_discovery import checkpoint

JOINT = "28a87d717d54a38622975263fd0ff5fce8e6279dbef2d103cf789df36fec4eaa"


def assess_fold(fold: dict) -> dict:
    """Exact tolerance breakpoints. Never infer a noise law from the assessed rows."""
    if fold["status"] == "no selected fit":
        return fold
    variants = fold["variants"]
    if any(v["warnings"] for v in variants):
        raise ValueError("Check flagged forecast domains before attribution")
    claims = np.array([v["truth"] for v in variants])
    original = np.array([v["lagged_target"] is None for v in variants])
    errors = np.asarray([v["error"] for v in variants], float)
    if not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("Invalid forecast discrepancy")
    distances = np.asarray(fold["distances"])
    all_met = claims.all(axis=1)

    def first(mask: np.ndarray) -> dict | None:
        if not mask.any():
            return None
        j = int(np.where(mask, errors, np.inf).argmin())
        return {"index": j, "error": float(errors[j])}

    def compare(mask: np.ndarray) -> dict:
        return {"yes": first(mask), "no": first(~mask)}

    cells = {
        "original_met": first(original & all_met),
        "original_violated": first(original & ~all_met),
        "extra_met": first(~original & all_met),
        "extra_violated": first(~original & ~all_met),
    }
    # The first entry of each cell suffices for the joint decision. Include
    # every distinct threshold to expose clause-level changes and witnesses.
    path = []
    for threshold in np.unique(np.r_[0.0, errors]):
        r = specification_diagnosis.diagnose(
            errors <= threshold, claims, original, distances
        )
        path.append({"tolerance": float(threshold), **r})
    return {
        **{k: v for k, v in fold.items() if k != "distances"},
        "first": cells,
        "floor": {
            "specification": compare(all_met),
            "original": compare(original),
            "claims": [compare(c) for c in claims.T],
        },
        "path": path,
    }


def run(
    root: Path,
    joint: Path | None = None,
    revised: Path | None = None,
    source: Path | None = None,
) -> dict:
    """Resume sealed stages or fail before reusing a different experiment."""
    if len({v is None for v in (joint, revised, source)}) != 1:
        raise ValueError("Supply all three training archives or none")
    previous = {"folds": {}}
    study = diagnosis_archive.study
    files = [
        __file__,
        checkpoint.__code__.co_filename,
        *[
            m.__file__
            for m in (
                specification_diagnosis,
                diagnosis_controls,
                mechanism_controls,
                specification_contrast,
                diagnosis_archive,
                study,
                study.pilot,
                study.integrated_forecast,
                study.solver,
                study.mechanism_rivals,
                study.input_removal_control,
            )
        ],
        study._input.__code__.co_filename,
    ]
    if joint:
        previous = sealed_read(joint / "results.json")
        if previous["artifact_sha256"] != JOINT:
            raise ValueError("Expected the locked joint training study")
    lock = sealed_write(
        root / "plan.json",
        {
            "training_only": True,
            "joint": previous.get("artifact_sha256"),
            "folds": sorted(previous["folds"]),
            "python": platform.python_version(),
            "versions": {
                k: version(k)
                for k in ["numpy", "scipy"] + (["casadi"] if joint else [])
            },
            "files": {
                Path(f).name: sha256(Path(f).read_bytes()).hexdigest() for f in files
            },
            "heights": diagnosis_controls.DESIGNS,
            "null_draws": diagnosis_controls.DRAWS,
            "systems": diagnosis_controls.N,
        },
    )
    key = lock["artifact_sha256"]
    controls = {
        k: checkpoint(root, k, key, partial(diagnosis_controls.simulate, heights))
        for k, heights in diagnosis_controls.DESIGNS.items()
    }
    stress = checkpoint(root, "stress", key, diagnosis_controls.stress)
    fast = checkpoint(root, "fast", key, diagnosis_controls.fast_response)
    folds = {}
    for label, old in previous["folds"].items():
        replay = checkpoint(
            root,
            label + "/comparison",
            key,
            partial(
                diagnosis_archive.load_fold,
                joint,
                revised,
                source,
                label,
                old,
                previous["plan"],
            ),
        )
        folds[label] = assess_fold(replay)
        print(label, replay["status"], len(replay["variants"]), flush=True)
    return sealed_write(
        root / "results.json",
        {
            "plan": key,
            "controls": controls,
            "stress": stress,
            "fast": fast,
            "folds": folds,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    for name in ("joint", "revised", "source"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    with _lock(args.root):
        results = run(args.root, args.joint, args.revised, args.source)
    print(json.dumps({"result": results["artifact_sha256"], "training_only": True}))
