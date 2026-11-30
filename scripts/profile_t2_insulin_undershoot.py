"""Training-only loss profile of insulin suppression at the fitted endpoint."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import t2_insulin_undershoot_fits as engine
from scripts.run_t2_insulin_undershoot import DEFAULT
from scripts.t2_meal_forecast_metrics import event_metrics

GAINS = (0, 0.1, 0.25, 0.5, 1, 2)


def profile(endpoint: dict, rows: dict) -> dict:
    """Replay fixed coefficients, scoring all targets equally on each complete event."""
    if (
        endpoint["family"] != "glucose_suppression"
        or not endpoint["qualified"]
        or set(endpoint["fit_ids"]) != set(rows)
        or any(
            not k.startswith("train_") or r["trajectory_id"] != k
            for k, r in rows.items()
        )
        or not rows
    ):
        raise ValueError(
            "Require the fitted suppression endpoint and its training cohort"
        )
    variances = {k: v**2 for k, v in endpoint["scales"].items()}
    table = {}
    for gain in GAINS:
        candidate = endpoint | {
            "parameters": endpoint["parameters"] | {"suppression_gain": gain}
        }
        events = {}
        for key, row in rows.items():
            supplied = row | {
                "targets": {k: [row["targets"][k][0]] for k in ("Gp", "I")}
            }
            pred = engine.predict(candidate, supplied)
            obs = row["targets"]
            m = event_metrics(
                row["time"], row["inputs"][engine.MEAL], obs, pred, variances
            )
            j = 1 + int(np.argmin(obs["I"][1:]))
            events[key] = {
                "nmse": m["nmse"],
                "target_nmse": m["target_nmse"],
                "time_at_observed_nadir": float(row["time"][j]),
                "observed_nadir": float(obs["I"][j]),
                "predicted_at_nadir": float(pred["I"][j]),
                "signed_error_at_nadir": float(pred["I"][j] - obs["I"][j]),
                "observed_Gp_at_nadir": float(obs["Gp"][j]),
                "predicted_Gp_at_nadir": float(pred["Gp"][j]),
            }
        table[str(gain)] = {
            "events": events,
            "mean_nmse": float(np.mean([r["nmse"] for r in events.values()])),
            "mean_target_nmse": {
                k: float(np.mean([r["target_nmse"][k] for r in events.values()]))
                for k in engine.TARGETS
            },
        }
    changes = {
        key: table["1"]["events"][key]["nmse"] - table["0"]["events"][key]["nmse"]
        for key in rows
    }
    return {
        "gains": list(GAINS),
        "profile": table,
        "fitted_gain": endpoint["parameters"]["suppression_gain"],
        "fasting_glucose": endpoint["fasting_glucose"],
        "zero_to_one_descending_nmse_change": [
            {"event": k, "change": changes[k]}
            for k in sorted(changes, key=changes.get, reverse=True)
        ],
    }


def run(root: Path) -> dict:
    """Authenticate the exported model and source training data before replay."""
    model = sealed_read(root / "deployment/revised/model.json")
    plan = sealed_read(root / "plan.json")
    manifest = sealed_read(root / "deployment/manifest.json")
    rows = engine.load_rows()
    if (
        manifest["models"].get("revised") != model["artifact_sha256"]
        or plan["artifact_sha256"] != model["plan_sha256"]
        or model["constructor_sha256"]
        != hashlib.sha256(Path(engine.__file__).read_bytes()).hexdigest()
        or plan["training_sha256"] != content_sha256(rows)
    ):
        raise ValueError(
            "Gain profile requires matching model, constructor and training data"
        )
    return sealed_write(
        root / "gain-profile.json",
        {
            "model_sha256": model["artifact_sha256"],
            "training_sha256": plan["training_sha256"],
            "scope": "in_sample",
            "optimizer_calls": 0,
            **profile(model["endpoint"], rows),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    print(run(parser.parse_args().root)["artifact_sha256"])
