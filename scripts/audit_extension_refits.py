"""Replay every event guard on frozen old fits, including deferred checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import common_admission as gates
from autoformalism.research import public_family_extension as ext
from autoformalism.research.staged_fitted_direction import _Linearization
from autoformalism.staged_topology import content_hash
from scripts import public_interpretation as old
from scripts import run_role_constraints as trial


def _local_slope(original: dict, revision: dict, request: dict) -> dict | None:
    """Bound the partial derivative of a linear driver plus one tanh term."""
    spec, fit = revision["spec"], revision["fit"]
    change = spec["extension"]
    target, source = change["target"], change["source"]
    if (
        change["kind"] != "tanh"
        or source not in original["fit"]["effective_sources"][target]
    ):
        return None
    reply = {"kind": "tanh", "source": source}
    before = original["spec"]
    if ext.extend(before, request, reply) != spec:
        raise ValueError("Different extension equation")
    if source in before["graph"]["sources"]:
        return None
    # Evaluate the original derivative at the new coefficients, holding
    # differential states fixed, then bound the added term by sech² in [0,1].
    parameters = fit["parameters"].copy()
    gain = parameters.pop(change["gain"])
    base = _Linearization(
        before["graph"],
        before["formula"],
        original["fit"] | {"parameters": parameters},
        [target],
    )
    if target not in base.states or source not in base.forcings:
        return None
    value = base.b[base.states.index(target), base.forcings.index(source)]
    if not value.is_constant():
        return None
    slope = float(value)
    bounds = sorted([slope, slope + gain / request["drivers"][source]["scale"]])
    return {"source": source, "target": target, "bounds": bounds}


def _events(curves: list, scales: dict, limit: np.ndarray) -> list[dict]:
    """Find every event and target above its original error allowance."""
    errors = ext._losses(curves, scales)
    if errors.shape != limit.shape or not np.isfinite(errors).all():
        raise ValueError("Inconsistent event panel")
    return [
        {
            "event": curves[i]["trajectory_id"],
            "target": sorted(scales)[j],
            "error": float(errors[i, j]),
            "limit": float(limit[i, j]),
        }
        for i, j in np.argwhere(errors > limit)
    ]


def audit(reference: Path) -> dict:
    """Evaluate saved vector, same-form refit, and changed-form refit on training."""
    grid = reference / "grid"
    lock = sealed_read(reference / "frozen.json")
    receipts = sealed_read(grid / "frozen.json")
    plan = sealed_read(reference / "controls" / "plan.json")
    index = sealed_read(reference / "index.json")
    if (
        lock["family"]["grid"] != receipts["artifact_sha256"]
        or lock["controls"]
        != sealed_read(reference / "controls" / "frozen.json")["artifact_sha256"]
        or plan["artifact_sha256"]
        != sealed_read(reference / "controls" / "frozen.json")["plan"]
    ):
        raise ValueError("Previous training provenance differs")
    cases = {}
    for task, choices in lock["family"]["choices"].items():
        if not choices["nominated"]:
            continue
        label = index["tasks"][task]["expansion"]
        entry = plan["settings"]["inputs"][task]
        directory = trial.run.base.PUBLIC / plan["settings"]["releases"][task]
        rows = trial.run.base.events(directory, "train")
        if content_hash(rows) != entry["training"]:
            raise ValueError("Different training data")
        contract = entry["contract"]
        arms = {}
        for name in ("original", "refit", choices["nominated"]):
            key = f"{label}-{name}"
            arm = sealed_read(grid / "arms" / f"{key}.json")
            if arm["artifact_sha256"] != receipts["receipts"][key]:
                raise ValueError("Changed fit receipt")
            arms[name] = arm["result"]
        original = arms["original"]
        trial_data = ext.request(contract, original["spec"], original["fit"], rows)
        case = cases[task] = {"label": label}
        limit = None
        for name, arm in arms.items():
            fit, spec = arm["fit"], arm["spec"]
            forecast = gates.replay(spec, fit, rows, "train", contract)
            if forecast["reasons"] or fit["scales"] != original["fit"]["scales"]:
                raise ValueError("Unreliable replay or scaling")
            curves = forecast["curves"]
            if limit is None:
                limit = np.maximum(1.1 * ext._losses(curves, fit["scales"]), 1e-4)
            tests = gates.qualify(contract, spec, fit, rows, forecast)
            result = {
                "training_nmse": forecast["nmse"],
                "first_reasons": arm["audit"]["reasons"],
                "excess": _events(curves, fit["scales"], limit),
                "count": int(limit.size),
                "pairs": {
                    x: v["contrast"]["pairs"]
                    for x, v in tests["inputs"].items()
                    if "contrast" in v
                },
            }
            if name == choices["nominated"]:
                result.update(
                    extension=spec["extension"],
                    slope=_local_slope(original, arm, trial_data),
                )
                name = "extended"
            case[name] = result
    return {"reference": lock["artifact_sha256"], "cases": cases}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=trial.ROOT)
    args = cli.parse_args()
    data = sealed_write(args.root / "extension_replay.json", audit(old.ROOT))
    for name, case in data["cases"].items():
        print(
            name,
            len(case["refit"]["excess"]),
            len(case["extended"]["excess"]),
            case["extended"]["slope"],
        )
