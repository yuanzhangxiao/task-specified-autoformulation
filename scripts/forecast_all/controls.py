"""A separate identifiability control with a bounded or Gaussian error contract.

The construction input includes only a prompt and synthetic training rows.
Truth functions below are confined to data generation and scoring. In the
coupled design both possible worlds give the same observations pointwise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.cross_response import order_control
from scripts.graph_release import locks

from . import fit, issue

PROMPT = "Predict y. Use measured initial values. u cannot affect y."
N = 32
KNOTS = 17
NOISE = 0.01
SEED = 720186


def design(a: float, b: float, scale: float = 1.0) -> dict:
    """Two public ramps observed at equal times."""
    t = np.linspace(0.0, 1.0, KNOTS)
    return {
        "time": t.tolist(),
        "initial": {"y": 2.0},
        "inputs": {"u": (a * t).tolist(), "v": (scale * b * t).tolist()},
        "covariates": {},
        "auxiliaries": {},
    }


def mean(event: dict, world: str, scale: float) -> np.ndarray:
    """Two simple dynamics agree on u=v, then separate on a new schedule."""
    x = np.asarray(event["inputs"][world]) / (scale if world == "v" else 1.0)
    t = np.array(event["time"])
    return (
        event["initial"]["y"] + np.r_[0, np.cumsum((x[1:] + x[:-1]) * np.diff(t) * 0.5)]
    )


def generate(
    *, tied: bool, scale: float, world: str, gaussian: bool
) -> tuple[str, list[dict]]:
    """A complete factorial training design or its diagonal, with matched noise."""
    rng = np.random.default_rng(SEED)
    rows = []
    for j in range(N):
        a, b = ((1.0 if j % 2 else -1.0), (1.0 if (j // 2) % 2 else -1.0))
        e = design(a, a if tied else b, scale)
        y = mean(e, world, scale)
        if gaussian:
            y[1:] += rng.normal(scale=NOISE, size=len(y) - 1)
        e.pop("initial")
        rows.append(
            e | {"targets": {"y": y.tolist()}, "trajectory_id": f"train_{j:03}"}
        )
    clause = (
        f"Gaussian SD for y = {NOISE}." if gaussian else "Error bound for y = 1e-7."
    )
    return PROMPT + " " + clause, rows


def bound(event: dict, scale: float, yhat: list[float]) -> dict:
    """Worst-case squared error for the two compatible noise-free mean curves."""
    a = mean(event, "u", scale)[1:]
    b = mean(event, "v", scale)[1:]
    f = np.array(yhat[1:])
    left = float(np.mean((a - f) ** 2))
    right = float(np.mean((b - f) ** 2))
    limit = float(np.mean((a - b) ** 2) / 4)
    midpoint = float(np.mean((f - (a + b) / 2) ** 2))
    if not np.isclose((left + right) / 2, limit + midpoint, rtol=1e-12, atol=1e-14):
        raise ArithmeticError("Two-world risk identity failed")
    return {
        "mse_u": left,
        "mse_v": right,
        "minimax_if_tied": limit,
        "midpoint_loss": midpoint,
    }


def _panel() -> dict:
    return {
        "same": {"tied": True, "scale": 1.0, "world": "u", "gaussian": True},
        "units": {"tied": True, "scale": 0.1, "world": "u", "gaussian": True},
        "separate_u": {"tied": False, "scale": 1.0, "world": "u", "gaussian": True},
        "separate_v": {"tied": False, "scale": 1.0, "world": "v", "gaussian": True},
        "bounded_u": {"tied": False, "scale": 1.0, "world": "u", "gaussian": False},
        "bounded_v": {"tied": False, "scale": 1.0, "world": "v", "gaussian": False},
    }


def _run(path: Path, cfg: dict) -> dict:
    text, rows = generate(**cfg)
    text2, rows2 = generate(**(cfg | {"world": "v"}))
    if cfg["tied"] and any(
        not np.allclose(a["targets"]["y"], b["targets"]["y"], rtol=0, atol=1e-14)
        for a, b in zip(rows, rows2, strict=True)
    ):
        raise ValueError("Training worlds are distinguishable")
    if text != text2:
        raise ValueError("Prompt depends on the truth")
    order_control._write(path / "public", text, rows)
    data = fit.one(path / "study", path / "public")
    bundle = issue.context(
        path / "study/numerical", path / "study/base", data["artifact_sha256"]
    )
    scale = cfg["scale"]
    events = [design(1.0, 1.0, scale), design(1.0, -1.0, scale)]
    result = issue.predict(bundle, events)
    frozen = sealed_write(path / "forecasts.json", result)
    science = sealed_read(path / "study/base/study/basis/public/report.json")
    if frozen["scientific_review"] != science["scientific_review"]:
        raise ValueError("Forecast changed assessment")
    findings = []
    for event, row in zip(events, frozen["forecasts"], strict=True):
        curve = row["attempts"][row["method"]]["predicted"]["y"]
        risk = bound(event, scale, curve)
        if not cfg["tied"]:
            risk = {"mse": risk["mse_" + cfg["world"]]}
        findings.append(
            {
                "method": row["method"],
                "support": row["support"],
                "last": curve[-1],
                **risk,
            }
        )
    statements = frozen["scientific_review"]["statements"]
    return {
        "decision": frozen["original_action"],
        "route": frozen["original_route"],
        "review": frozen["scientific_review"]["assessment"],
        "assessment": {k: v.get("status") for k, v in statements.items()},
        "receipt": frozen["artifact_sha256"],
        "matched": findings[0],
        "different": findings[1],
    }


def run(root: Path) -> dict:
    """Store complete predictions and the matched counterfactual risk calculation."""
    with _lock(root):
        code = {
            "forecast": issue.identity(),
            "control": content_hash(Path(__file__).read_text()),
        }
        pin = locks.pin(root, _panel(), code)
        outcomes = {}
        for name, cfg in _panel().items():
            path = root / name
            with _lock(path):
                outcomes[name] = _run(path, cfg)
        return sealed_write(root / "summary.json", {"plan": pin, "controls": outcomes})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.root), indent=2))
