"""Frozen diagnostic alternatives for typed paths on training complements."""

from __future__ import annotations

import argparse
import json
import platform
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import input_removal_control, integrated_forecast
from autoformalism.research import trajectory_function_fitting as solver
from scripts import (
    mechanism_controls,
    mechanism_evidence,
    mechanism_rivals,
    specification_contrast,
)
from scripts import (
    run_specification_evidence as pilot,
)
from scripts.run_integrated_training import _input
from scripts.run_public_cstr_discovery import checkpoint

# Noise SD relative to the original fit scale, correlation length relative to
# event duration and spread of a positive multiplicative readout adjustment.
GRID = list(product((0.25, 0.5, 0.1), (0.05, 0.2), (0.25, 0.0)))
LIMIT = 256


def _masked(signals: list[dict]) -> list:
    """Use only the model interface for forecast construction and simulation."""
    return solver._rows(
        [
            {
                "trajectory_id": f"train_design_{i}",
                "targets": {k: [v] * len(s["time"]) for k, v in s["initial"].items()},
                **{k: s[k] for k in ("inputs", "time", "covariates", "auxiliaries")},
            }
            for i, s in enumerate(signals)
        ],
        "train",
    )


def _run(spec: dict, rows: list, targets: list, steps: int) -> list[np.ndarray]:
    formula = spec["formula"]
    ode = solver._Rollout(spec["graph"], formula, targets, steps)
    p = [formula["parameters"][k] for k in ode.parameters]
    values = ode.run([ode.record(e) for e in rows], p)
    return [y.T for y, _ in values]


def _construct(model: dict, fitting: list) -> dict:
    """Choose all replacements and compile the entire bank using A only."""
    signals = [integrated_forecast.inputs(e) for e in fitting]
    spec = model["spec"] | {
        "formula": model["spec"]["formula"] | {"parameters": model["fit"]["parameters"]}
    }
    targets = model["contract"]["targets"]
    generated = sorted(spec["graph"]["variable_types"])
    forecast = _run(spec, _masked(signals), generated, model["fit"]["rk4_substeps"])
    centers = {}
    for j, k in enumerate(generated):
        centers[k] = float(np.median([y[0, j] for y in forecast]))
    for field in ("inputs", "auxiliaries"):
        for name in signals[0][field]:
            centers[name] = float(np.median([e[field][name][0] for e in signals]))
    typed, variants = mechanism_rivals.generate(model, centers, LIMIT)
    covered = {x["requirement_id"] for x in model["contract"]["required_paths"]}
    untested = [
        r["text"] for r in model["contract"]["requirements"] if r["id"] not in covered
    ]
    return {
        "claims": typed,
        "variants": variants,
        "centers": centers,
        "untested": untested,
        "targets": targets,
    }


def _predict(model: dict, bank: dict, signals: list[dict]) -> dict:
    """Replay all alternatives on the same input schedules before scoring."""
    frozen = integrated_forecast.predict(model, signals)
    rows = _masked(signals)
    targets = bank["targets"]
    scales = np.array([model["fit"]["scales"][k] for k in targets])
    domains = model["contract"]["target_domains"]
    forecasts, diagnostics = [], []
    for i, entry in enumerate(bank["variants"]):
        low, high = [
            _run(entry["spec"], rows, targets, n)
            for n in solver.replay_grid(model["fit"]["rk4_substeps"])
        ]
        gap = max(
            float(np.max(np.abs(a - b) / scales))
            for a, b in zip(low, high, strict=True)
        )
        if gap > 0.01:
            raise ValueError("Unresolved numerical grid in a competing forecast")
        if i == 0 and any(
            not np.array_equal(x, np.column_stack([r[k] for k in targets]))
            for x, r in zip(high, frozen, strict=True)
        ):
            raise ValueError("Reference disagrees with locked predictions")
        warnings = []
        for j, k in enumerate(targets):
            minimum = min(float(m[:, j].min()) for m in high + low)
            if (domains[k] == "positive" and minimum <= 0) or (
                domains[k] == "nonnegative" and minimum < -1e-10
            ):
                warnings.append(k)
        forecasts.append([y.tolist() for y in high])
        diagnostics.append(
            {"id": entry["id"], "grid_gap": gap, "sampled_domain_warnings": warnings}
        )
    return {"predictions": forecasts, "diagnostics": diagnostics}


def _score(model: dict, bank: dict, forecasts: dict, rows: list) -> dict:
    """Open only the omitted training outcomes for this locked comparison."""
    scales = np.array([model["fit"]["scales"][k] for k in bank["targets"]])
    truth = np.array([v["truth"] for v in bank["variants"]], bool)
    values = [np.column_stack([e["targets"][k] for k in bank["targets"]]) for e in rows]
    time = [e["time"] for e in rows]
    pred = [
        np.stack(row, axis=-1) for row in zip(*forecasts["predictions"], strict=True)
    ]
    grid = [
        mechanism_evidence.assess(time, values, pred, scales, truth, *g) for g in GRID
    ]
    return {
        "claims": bank["claims"],
        "untested": bank["untested"],
        "grid": grid,
        "variants": [
            d | {"edits": v["edits"], "truth": v["truth"]}
            for d, v in zip(forecasts["diagnostics"], bank["variants"], strict=True)
        ],
    }


def _study_fold(root, label, key, revised, source):
    model, rows, record = pilot.archive(revised, source, label)
    if not model:
        return {"status": "no selected fit"}
    _, fitting, data = _input(label.split("/")[0], record["fitting"]["omitted"])
    if data != record["fitting"]:
        raise ValueError("Fitting fold changed")
    bank = checkpoint(root, label + "/rivals", key, partial(_construct, model, fitting))
    signals = [integrated_forecast.inputs(r) for r in rows]
    frozen = checkpoint(
        root, label + "/predictions", key, partial(_predict, model, bank, signals)
    )
    scored = checkpoint(
        root, label + "/score", key, partial(_score, model, bank, frozen, rows)
    )
    return {
        "status": "diagnostic",
        "events": record["fitting"]["omitted"],
        "choice": record["choice"],
        **scored,
    }


def run(root: Path, revised: Path | None = None, source: Path | None = None) -> dict:
    """Run the synthetic experiment, optionally with the entire archive."""
    if (revised is None) != (source is None):
        raise ValueError("Supply both archives or neither")
    labels = []
    if revised:
        lock = sealed_read(revised / "locked.json")
        if lock["artifact_sha256"] != pilot.LOCK:
            raise ValueError("Unrecognized archive")
        labels = sorted(k for k in lock["choices"] if "/fold-" in k)
    files = [
        __file__,
        *(
            m.__file__
            for m in (
                mechanism_rivals,
                mechanism_controls,
                mechanism_evidence,
                pilot,
                solver,
                specification_contrast,
                integrated_forecast,
                input_removal_control,
            )
        ),
        checkpoint.__code__.co_filename,
        _input.__code__.co_filename,
    ]
    plan = sealed_write(
        root / "plan.json",
        {
            "archive": pilot.LOCK if revised else None,
            "folds": labels,
            "grid": [list(g) for g in GRID],
            "limit": LIMIT,
            "training_only": True,
            "python": platform.python_version(),
            "versions": {
                k: version(k)
                for k in (["numpy", "scipy"] + (["casadi"] if labels else []))
            },
            "code": {
                Path(f).name: sha256(Path(f).read_bytes()).hexdigest() for f in files
            },
        },
    )
    key = plan["artifact_sha256"]
    simulation = checkpoint(root, "control", key, mechanism_controls.simulate)
    results = {}
    for label in labels:
        results[label] = _study_fold(root, label, key, revised, source)
        print(
            label,
            results[label]["status"],
            len(results[label].get("variants", [])),
            flush=True,
        )
    return sealed_write(
        root / "results.json", {"plan": key, "controls": simulation, "folds": results}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--revised", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    with _lock(args.root):
        results = run(args.root, args.revised, args.source)
    print(json.dumps({"result": results["artifact_sha256"], "training_only": True}))
