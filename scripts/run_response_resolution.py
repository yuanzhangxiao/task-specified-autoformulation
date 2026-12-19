"""Audit conditional mechanism evidence on sealed training forecasts and simulations."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from scipy.special import softmax

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import (
    discrepancy_calibration as dc,
)
from scripts import (
    fit_skip_replay as old,
)
from scripts import (
    isolated_response,
)
from scripts import (
    recovery_census as census,
)
from scripts import (
    recovery_evidence as evidence,
)
from scripts import (
    resolution_controls as controls,
)
from scripts import (
    response_resolution as resolution,
)
from scripts import (
    run_discrepancy_calibration as replay,
)
from scripts.run_public_cstr_discovery import checkpoint

CALIBRATION = "8624d48ef76a344413ea52aca970b66b30d57d0885466914e2f62e6782d58b34"


def _leaders(
    blocks: dict,
    errors: list[np.ndarray],
    labels: np.ndarray,
    prior: np.ndarray,
    laws: tuple[dc.Law, ...],
) -> list[dict]:
    """Compare leading full-resolution slots on both sides of every claim."""
    given = blocks["full"].sum(axis=0)
    mass = dc._log_mass(prior, given)

    def describe(keep):
        choices = np.flatnonzero(keep)
        if not len(choices):
            return None
        i = int(choices[mass[keep].argmax()])
        a = np.concatenate([x[:, :, i] for x in errors])
        dd = np.concatenate([np.diff(x[:, :, i], n=2, axis=0) for x in errors])
        return {
            "slot": i,
            "conditional_weight": float(softmax(mass[keep]).max()),
            "rmse": float(np.sqrt(np.mean(a * a))),
            "second_difference_rms": float(np.sqrt(np.mean(dd * dd)))
            if dd.size
            else None,
            "by_output": np.sqrt(np.mean(a * a, axis=0)).tolist(),
            "law": [vars(laws[k]) for k in given[:, i].argmax(axis=-1)],
        }

    return [{"with": describe(h), "without": describe(~h)} for h in labels.T]


def _fold(
    label: str,
    case: dict,
    pools: list,
    previous: Path,
    source: Path,
    historical: dict,
    base: dict,
) -> dict:
    """Replay the same predictors and require numerical agreement before attribution."""
    if base["status"] != "assessed":
        return base
    _, rows, record = census.joint.pilot.archive(previous, source, label)
    info = case["inputs"]
    if (
        record["choice"] != case["prior"]
        or record["fitting"] != info
        or info["omitted"] != base["events"]
        or [r["trajectory_id"] for r in rows] != base["events"]
        or set(info["events"]) & set(info["omitted"])
    ):
        raise ValueError("Training split changed")
    pred = evidence.forecast(
        case, pools, [census.joint.integrated_forecast.inputs(r) for r in rows]
    )
    if historical["records"] != [
        v | {"error": r["error"]}
        for v, r in zip(pred["rows"], historical["records"], strict=True)
    ] or any(
        base[k] != pred[k] for k in ("targets", "claims", "untested", "diagnostic_only")
    ):
        raise ValueError("Unrecognized forecast or labels")
    times, errors = old._block(rows, pred)
    labels = np.asarray([r["truth"] for r in pred["rows"]], bool)
    laws = dc.families()["shared"].laws
    blocks = resolution.likelihoods(times, errors, laws)
    arms = {}
    for method in ("pattern", "candidate"):
        prior = evidence._prior(labels, method)
        trajectory = resolution.summarize(blocks, prior, labels)
        saved = base["methods"]["shared"][method]
        dense = trajectory["full"]
        if not np.allclose(
            dense["probability"], saved["all_once"][1:], rtol=1e-8, atol=1e-8
        ) or not np.allclose(
            np.array(dense["log_odds"], float),
            np.array(saved["log_odds"], float),
            rtol=1e-8,
            atol=1e-6,
            equal_nan=True,
        ):
            raise ValueError("Changed full-resolution posterior")
        arms[method] = {
            "path": trajectory,
            "selection": [
                resolution.inner_choice(blocks, prior, errors, times, j)
                for j in range(len(times))
            ],
            "predictive": resolution.leave_out(blocks, prior, rows, pred),
        }
    pi = evidence._prior(labels, "pattern")
    return {k: v for k, v in base.items() if k not in ("coarse", "methods")} | {
        "arms": arms,
        "sensitivity": [
            resolution.sensitivity(arms, i) for i in range(labels.shape[1])
        ],
        "events_effect": resolution.attribute(blocks, pi, labels, axis=0),
        "outputs_effect": resolution.attribute(blocks, pi, labels, axis=1),
        "leading": _leaders(blocks, errors, labels, pi, laws),
        "pairs": isolated_response.audit(rows, pred),
    }


def run(
    root: Path,
    *,
    archive: Path,
    calibration: Path,
    source: Path,
    orion: Path,
    previous: Path,
    seed: int,
    draws: int,
) -> dict:
    """Run a bounded, training-only comparison with deterministic fold checkpoints."""
    original = sealed_read(calibration / "plan.json")
    verified = sealed_read(calibration / "results.json")
    cases = census.inventory(source, orion, previous)
    pools, historical = old.load(archive, cases)
    if (
        verified["artifact_sha256"] != CALIBRATION
        or verified["plan"] != original["artifact_sha256"]
        or original["training_only"] is not True
        or original["inventory"] != content_hash(cases)
        or original["folds"] != {k: c["inputs"] for k, c in cases.items()}
        or original["protocols"]
        != {r: replay._protocol(r) for r in original["protocols"]}
    ):
        raise ValueError("Need matching noiseless training archive")
    paths = [
        __file__,
        checkpoint.__code__.co_filename,
        controls.log_posterior.__code__.co_filename,
        *[
            m.__file__
            for m in (
                dc,
                isolated_response,
                old,
                evidence,
                controls,
                controls.mc,
                controls.controls,
                resolution,
                replay,
                census.joint.pilot,
            )
        ],
    ]
    plan = sealed_write(
        root / "plan.json",
        {
            "training_only": True,
            "calibration": CALIBRATION,
            "code": {Path(f).name: content_hash(Path(f).read_text()) for f in paths},
            "implementation": census.implementation(),
            "folds": original["folds"],
            "seed": seed,
            "draws": draws,
            "stages": list(resolution.STAGES),
        },
    )
    key = plan["artifact_sha256"]
    simulated = checkpoint(
        root, "controls", key, partial(controls.simulate, seed, draws)
    )
    folds = {}
    for label, case in cases.items():
        folds[label] = checkpoint(
            root,
            label + "/evidence",
            key,
            partial(
                _fold,
                label,
                case,
                pools[label],
                previous,
                source,
                historical[label],
                verified["folds"][label],
            ),
        )
        print(label, folds[label]["status"], flush=True)
    return sealed_write(
        root / "results.json", {"plan": key, "controls": simulated, "folds": folds}
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "calibration", "source", "orion", "previous"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--seed", type=int, default=4205)
    cli.add_argument("--draws", type=int, default=20000)
    args = cli.parse_args()
    with _lock(args.root):
        print(run(**vars(args))["artifact_sha256"])
