"""Test a nominated one-coefficient change on all fitting events at fixed dynamics."""

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_isolated_input_revision as run


def gain_effect(residual, response, gain: float) -> dict:
    """Return the complete interval of gains that preserve one event's sampled MSE."""
    r, h = np.asarray(residual, dtype=float), np.asarray(response, dtype=float)
    if (
        r.ndim != 1
        or not r.size
        or r.shape != h.shape
        or not np.isfinite(r).all()
        or not np.isfinite(h).all()
        or not np.isfinite(gain)
    ):
        raise ValueError("Expected finite aligned residual and unit-response traces")
    q, b = float(h @ h / r.size), float(r @ h / r.size)
    optimum = b / q if q else None
    return {
        "mse_before": float(np.mean(r**2)),
        "mse_at_nominated_gain": float(np.mean((r - gain * h) ** 2)),
        "mean_squared_response": q,
        "mean_residual_times_response": b,
        "best_single_gain": optimum,
        "nonworsening_interval": sorted((0.0, 2.0 * optimum)) if q else None,
    }


def common_interval(effects: dict) -> list[float] | None:
    """Intersect the informative intervals. A zero response permits every gain."""
    active = [
        r["nonworsening_interval"]
        for r in effects.values()
        if r["nonworsening_interval"] is not None
    ]
    return [max(v[0] for v in active), min(v[1] for v in active)] if active else None


def audit(root: Path, public: Path) -> dict:
    """Load the nominated term and scalar rates from the fitting stage alone."""
    plan = sealed_read(root / "plan.json")
    roster = sealed_read(root / "fitting-roster.json")
    fitting = sealed_read(root / "fitting.json")
    key = fitting["arms"]["control"]["best_eligible"]
    rate_id = roster["incumbent"]["id"]
    if (
        plan["protocol"] != "isolated-input-revision-1"
        or plan["train_sha256"] != run.prior._hash(public / "train.json")
        or roster["plan"] != plan["artifact_sha256"]
        or fitting["roster"] != roster["artifact_sha256"]
        or key != f"control/{rate_id}"
    ):
        raise ValueError("Expected the matched fitting incumbent and training packet")
    receipt = sealed_read(root / "fits" / (key + ".json"))
    rates = roster["incumbent"]["rates"]
    if receipt["upstream"] != run.paths.digest(
        [roster["artifact_sha256"], "control", rates]
    ):
        raise ValueError("Wrong incumbent forecast")
    model = receipt["result"]["model"]
    name, names = fitting["target"], model["names"]
    selected = roster["nomination"]["selected"]
    choice = next(
        c for c in roster["nomination"]["candidates"] if c["term"] == selected
    )
    rows = run.paths.prior.fixed.pilot.load_rows(public, "train")
    effects = {}
    for k in roster["fitting_events"]:
        if not k.startswith("train_") or k in effects:
            raise ValueError("Expected unique fitting events")
        row = rows[k]
        y = np.asarray(row["targets"][name]) - run.forecast(model, row, name)
        x = np.column_stack([row["supplied"][n] for n in names])
        h = run.nomination.product.direct._product_column(
            row["time"], x, rates[0], names, selected
        )
        effects[k] = gain_effect(y, h, choice["gain"])
    return sealed_write(
        root / "gain-transfer.json",
        {
            "protocol": "single-input-gain-transfer-1",
            "roster": roster["artifact_sha256"],
            "incumbent_fit": receipt["artifact_sha256"],
            "code": run.prior._hash(Path(__file__)),
            "term": selected,
            "nominated_gain": choice["gain"],
            "fitting_events": effects,
            "nonworsening_interval": common_interval(effects),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    out = audit(**vars(parser.parse_args()))
    print(
        json.dumps(
            {
                "nominated": out["nominated_gain"],
                "interval": out["nonworsening_interval"],
            }
        )
    )
