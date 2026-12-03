"""Independently replay a frozen latent ODE and fit its zero-latent control."""

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import public_latent_equations as latent
from autoformalism.staged_topology import content_hash
from scripts import run_public_cstr_discovery as scalar
from scripts import run_public_latent_discovery as search


def independent_forecast(
    model: dict, time, initial: float, supplied: dict
) -> np.ndarray:
    """Integrate the original equations with DOP853, restarting at each knot."""
    if set(supplied) != set(model["names"]) or model["target"] in supplied:
        raise ValueError("independent forecast requires the declared exogenous inputs")
    time = np.asarray(time, float)
    forcing = np.empty((len(time), 0))
    if model["names"]:
        forcing = np.column_stack([supplied[k] for k in model["names"]])
    u = forcing - model["input_centers"]
    p = np.asarray(model["rates"])
    g = np.asarray(model["direct_gains"])
    b = np.asarray(model["latent_gains"])
    src = [model["names"].index(n) for n in model["drivers"]]
    state = np.r_[initial, model["latent_initials"]]
    predicted = [initial]

    def rhs(s, yz, left, slope):
        level = left + s * slope
        dy = (
            -p[0] * (yz[0] - model["target_center"])
            + model["offset"]
            + g @ level
            + sum(yz[1:])
        )
        return np.r_[dy, -p[1:] * yz[1:] + b * level[src]]

    for i, h in enumerate(np.diff(time)):
        result = solve_ivp(
            rhs,
            (0.0, h),
            state,
            args=(u[i], (u[i + 1] - u[i]) / h),
            method="DOP853",
            rtol=1e-12,
            atol=1e-13,
        )
        if not result.success:
            raise RuntimeError(result.message)
        state = result.y[:, -1]
        predicted.append(state[0])
    return np.array(predicted)


def training_sensitivity(model: dict, rows: dict) -> dict:
    """Measure local parameter rank and influence of each frozen hidden state."""
    if not rows or any(not i.startswith("train_") for i in rows):
        raise ValueError("sensitivity figures use only training events")
    events = [scalar.inputs(row, model["target"]) for row in rows.values()]

    def predictions(candidate):
        return np.concatenate([latent.forecast(candidate, **e) for e in events])

    original = predictions(model)
    columns, labels = [], []
    for key in ["rates", "offset", "direct_gains", "latent_gains", "latent_initials"]:
        for j, base in enumerate(np.atleast_1d(model[key])):
            step = 1e-5 * max(abs(base), 1)
            if key == "rates":
                step = min(step, base / 2)
            plus, minus = deepcopy(model), deepcopy(model)
            if key == "offset":
                plus[key], minus[key] = base + step, base - step
            else:
                plus[key][j], minus[key][j] = base + step, base - step
            columns.append((predictions(plus) - predictions(minus)) / (2 * step))
            labels.append(key if key == "offset" else f"{key}[{j}]")
    jac = np.column_stack(columns)
    norm = np.linalg.norm(jac, axis=0)
    sing = np.linalg.svd(jac / np.where(norm > 0, norm, 1), compute_uv=False)
    terms = []
    for j, name in enumerate(model["drivers"]):
        reductions = {}
        for key in ["latent_gains", "latent_initials", "both"]:
            changed = deepcopy(model)
            for attr in ["latent_gains", "latent_initials"] if key == "both" else [key]:
                changed[attr][j] = 0.0
            difference = predictions(changed) - original
            reductions[key] = {
                "rmse_change": float(np.sqrt(np.mean(difference**2))),
                "max_abs_change": float(max(abs(difference))),
            }
        terms.append({"source": name, "removal_no_refit": reductions})
    return {
        "components": terms,
        "jacobian": {
            "parameters": labels,
            "norms": norm.tolist(),
            "normalized_singular_values": sing.tolist(),
            "rank_threshold_relative": 1e-8,
            "rank": int(sum(sing > sing[0] * 1e-8)),
            "condition": float(sing[0] / sing[-1]) if sing[-1] else None,
        },
    }


def zero_control(root: Path, rows: dict, plan: dict, key: str) -> dict:
    """Freeze the zero-latent structure using the original fitting budgets."""
    target = plan["target"]

    def subset(stage):
        return [rows[i] for i in plan["split"][stage]]

    def fit(stage):
        return scalar.checkpoint(
            root,
            f"zero-{stage}",
            key,
            lambda: latent.fit(subset(stage), target, (), **plan["budget"]),
        )

    panels = {}
    for stage, assessment in [("fit", "discovery"), ("refit", "confirmation")]:
        scale = float(
            np.std(np.concatenate([r["targets"][target] for r in subset(stage)]))
        )
        panel = search._panel(fit(stage), subset(assessment), scale)
        panels[assessment] = scalar.summary(panel, "latent")
    return {"panels": panels, "model": fit("all")}


def run(root: Path, packet: Path) -> dict:
    """Freeze a training-only ablation, then score once and audit saved predictions."""
    audit = root / "latent-audit"
    with _lock(audit):
        plan = sealed_read(root / "plan.json")
        parent = sealed_read(root / "frozen.json")
        scalar_plan = sealed_read(root / "scalar" / "plan.json")
        for filename, expected in scalar_plan["public_files"].items():
            if hashlib.sha256((packet / filename).read_bytes()).hexdigest() != expected:
                raise ValueError(f"public data or specification changed: {filename}")
        if (
            parent["upstream"] != plan["artifact_sha256"]
            or scalar_plan["artifact_sha256"] != plan["scalar_plan"]
        ):
            raise ValueError("inconsistent discovery artifacts")
        config = sealed_write(
            audit / "plan.json",
            {
                "protocol": "public-latent-audit-1",
                "original_plan": plan["artifact_sha256"],
                "selected_frozen": parent["artifact_sha256"],
                "control_drivers": [],
                "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "scope": "post-selection evaluation of a fixed zero-latent model",
            },
        )
        key = config["artifact_sha256"]
        train = scalar.load_rows(packet, "train")
        zero = scalar.checkpoint(
            audit, "frozen-control", key, lambda: zero_control(audit, train, plan, key)
        )
        selected = parent["result"]["model"]
        sensitivity = scalar.checkpoint(
            audit,
            "training-sensitivity",
            key,
            lambda: training_sensitivity(selected, train),
        )
        val = scalar.load_rows(packet, "val")
        permitted = {i: scalar.inputs(row, plan["target"]) for i, row in val.items()}
        original = sealed_read(root / "forecasts.json")
        if original["upstream"] != content_hash([selected, permitted]):
            raise ValueError("forecast inputs differ from original evaluation")
        replay = scalar.checkpoint(
            audit,
            "independent-replay",
            content_hash([key, original["artifact_sha256"]]),
            lambda: {
                i: float(
                    max(
                        abs(independent_forecast(selected, **e) - original["result"][i])
                    )
                )
                for i, e in permitted.items()
            },
        )
        zero_panel = search._panel(
            zero["model"], list(val.values()), parent["result"]["scale"]
        )
        result = {
            "original": parent["artifact_sha256"],
            "control": zero,
            "control_validation": scalar.summary(zero_panel, "latent"),
            "control_validation_events": zero_panel,
            "selected_independent_max_abs": replay,
            "selected_training_sensitivity": sensitivity,
        }
        sealed_write(audit / "evaluation.json", result)
        return {
            k: result[k] for k in ("control_validation", "selected_independent_max_abs")
        } | zero["panels"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=search.OUTPUT)
    parser.add_argument("--public", type=Path, default=search.PUBLIC)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.public), indent=2))
