"""Reassess frozen forecasts with explicit sensor noise and discrepancy laws."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import (
    discrepancy_calibration as dc,
)
from scripts import (
    discrepancy_controls as controls,
)
from scripts import (
    fit_skip_replay as old,
)
from scripts import (
    recovery_census as census,
)
from scripts import (
    recovery_evidence as evidence,
)
from scripts import (
    replicate_noise,
)
from scripts import (
    run_automatic_construction as public,
)
from scripts.run_public_cstr_discovery import checkpoint


def noiseless(spec: dict) -> float:
    """This replay conditions on exact starts and verifies exact measurements."""
    for k in ("noise_sd_fraction", "initial_observation_noise"):
        if type(spec.get(k)) not in (float, int) or spec[k] != 0:
            raise ValueError("Require an explicit noiseless protocol for this replay")
    return 0.0


def _protocol(release: str) -> dict:
    if not release.isidentifier():
        raise ValueError("Invalid release")
    folder = public.PUBLIC / release
    spec = read_seal(folder / "specification.json")
    prompt = (folder / "proposer_prompt.txt").read_text()
    if (
        spec["benchmark_id"] != release
        or spec["public_prompt"].strip() != prompt.strip()
    ):
        raise ValueError("Changed protocol")
    return {
        "noise_sd": noiseless(spec),
        "prompt": content_hash(prompt),
        "specification": content_hash(spec),
    }


def _assess(
    label: str,
    case: dict,
    pools: list,
    reference: dict,
    previous: Path,
    source: Path,
    noise_sd: float,
) -> dict:
    """Preserve locked fitting and score without skipping any forecast slots."""
    info = case["inputs"]
    events = info["omitted"]
    if not pools:
        return {
            "status": "no_model",
            "reason": case["reason"],
            "events": events,
            "slots": 0,
        }
    _, rows, record = census.joint.pilot.archive(previous, source, label)
    if (
        record["choice"] != case["prior"]
        or record["fitting"] != info
        or [r["trajectory_id"] for r in rows] != events
        or len(set(events)) != len(events)
        or set(events) & set(info["events"])
    ):
        raise ValueError("Changed training split")
    signals = [census.joint.integrated_forecast.inputs(r) for r in rows]
    pred = evidence.forecast(case, pools, signals)
    if (
        reference["records"]
        != [
            v | {"error": r["error"]}
            for v, r in zip(pred["rows"], reference["records"], strict=True)
        ]
        or any(reference[k] != pred[k] for k in ("claims", "targets", "scales"))
        or reference["events"] != events
    ):
        raise ValueError("Changed forecast roster")
    result = {
        "slots": len(pred["rows"]),
        "events": events,
        **{k: pred[k] for k in ("claims", "targets", "untested", "diagnostic_only")},
    }
    if len(events) < 2:
        return result | {"status": "insufficient_calibration_events"}
    times, errors = old._block(rows, pred)
    labels = np.array([v["truth"] for v in pred["rows"]], bool)
    priors = {p: evidence._prior(labels, p) for p in ("pattern", "candidate")}
    evaluated = {
        name: dc.assess(times, errors, labels, priors, f, noise_sd=noise_sd)
        for name, f in dc.families().items()
    }
    # A fixed kernel has model-independent normalization. Verify that using
    # absolute densities leaves every historical posterior unchanged.
    for g in reference["grid"]:
        key = f"fixed_{g['sd']}_{g['correlation']}"
        p = evaluated[key][g["prior"]]["all_once"]
        if not np.allclose(p, g["all"], rtol=1e-7, atol=1e-8):
            raise ValueError("Inconsistent fixed-law posterior")
    # Exploratory sensitivity to dense sampling, never used to choose a law.
    coarse = {
        str(stride): dc.resolution_check(
            times,
            errors,
            labels,
            priors["pattern"],
            dc.families()["shared"],
            noise_sd=noise_sd,
            stride=stride,
        )
        for stride in (4, 16)
    }
    residuals = np.concatenate(errors, axis=0)
    return result | {
        "status": "assessed",
        "methods": evaluated,
        "coarse": coarse,
        "max_solver_change": max(v["grid_gap"] for v in pred["rows"]),
        "min_roster_rmse": float(np.sqrt(np.square(residuals).mean(axis=(0, 1)).min())),
        "worst_error": reference["floors"]["all"][1:],
    }


def run(
    root: Path,
    *,
    archive: Path,
    source: Path,
    orion: Path,
    previous: Path,
    seed: int,
    draws: int,
) -> dict:
    """Independently checkpoint controls and each training fold."""
    cases = census.inventory(source, orion, previous)
    pools, reference = old.load(archive, cases)
    protocols = {
        r: _protocol(r)
        for r in sorted({x["inputs"]["release"] for x in cases.values()})
    }
    for case in cases.values():
        info = case["inputs"]
        if protocols[info["release"]]["prompt"] != info["prompt_sha256"]:
            raise ValueError("Unbound public specification")
    files = [
        __file__,
        checkpoint.__code__.co_filename,
        controls.log_posterior.__code__.co_filename,
        *[
            m.__file__
            for m in (
                dc,
                controls,
                controls.mc,
                replicate_noise,
                old,
                evidence,
                census.joint.pilot,
            )
        ],
    ]
    plan = sealed_write(
        root / "plan.json",
        {
            "training_only": True,
            "archive": old.FITS,
            "assessment": old.REFERENCE,
            "seed": seed,
            "draws": draws,
            "protocols": protocols,
            "folds": {k: v["inputs"] for k, v in cases.items()},
            "code": {Path(f).name: content_hash(Path(f).read_text()) for f in files},
            "implementation": census.implementation(),
            "inventory": content_hash(cases),
            "families": {
                name: {
                    "laws": [asdict(law) for law in f.laws],
                    "amplitudes": list(map(list, f.amplitudes)),
                }
                for name, f in dc.families().items()
            },
        },
    )
    key = plan["artifact_sha256"]
    estimates = checkpoint(
        root, "replicates", key, partial(replicate_noise.controls, seed)
    )
    simulated = checkpoint(
        root, "controls", key, partial(controls.simulate, seed + 1, draws)
    )
    folds = {}
    for label, case in cases.items():
        sd = protocols[case["inputs"]["release"]]["noise_sd"]
        folds[label] = checkpoint(
            root,
            label + "/calibration",
            key,
            partial(
                _assess,
                label,
                case,
                pools[label],
                reference[label],
                previous,
                source,
                sd,
            ),
        )
        print(label, folds[label]["status"], flush=True)
    return sealed_write(
        root / "results.json",
        {"plan": key, "folds": folds, "replicates": estimates, "controls": simulated},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "source", "orion", "previous"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--seed", type=int, default=4203)
    cli.add_argument("--draws", type=int, default=20000)
    args = cli.parse_args()
    with _lock(args.root):
        print(run(**vars(args))["artifact_sha256"])
