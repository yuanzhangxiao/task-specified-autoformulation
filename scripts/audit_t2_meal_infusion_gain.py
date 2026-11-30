"""Profile the unexcited infusion gain at the frozen T2 forecasts without refitting."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_meal_revision_policy as trial
from scripts import t2_meal_revision_fits as engine


def audit(root: Path) -> dict:
    """Change only the infusion gain to both registered bounds and replay."""
    rows = engine.load_rows()
    choices = sealed_read(root / "choices.json")
    summary = sealed_read(root / "summary.json")
    if summary["choices_sha256"] != choices["artifact_sha256"]:
        raise ValueError("Choice identities differ")
    event = "train_015"
    (episode,) = (ep for ep in choices["episodes"] if event in ep["assessment_ids"])
    ids = episode["fit_ids"]
    if any(np.any(rows[k]["inputs"][engine.INFUSION]) for k in ids):
        raise ValueError("The diagnostic requires a completely unexcited fitting input")
    if not np.any(rows[event]["inputs"][engine.INFUSION]):
        raise ValueError("The assessment event requires active infusion")
    panel = sealed_read(root / "panels" / (episode["panel"] + ".json"))
    if panel["artifact_sha256"] != choices["panels"][episode["panel"]]:
        raise ValueError("Fit panel differs from the frozen choices")
    results = {}
    for arm, choice in episode["arms"].items():
        key = choice["fit"]
        if key is None:
            continue
        receipt = sealed_read(root / "fits" / episode["panel"] / f"{key}.json")
        model = receipt["endpoint"]
        if (
            receipt["artifact_sha256"] != panel["fit_digests"][key]
            or model["fit_ids"] != ids
        ):
            raise ValueError("Fit differs from the frozen panel")
        name = "i_infusion"
        _, low, high = engine.parameter_spec(model["family"])[name]
        bounds = []
        predictions = {k: engine.predict(model, rows[k]) for k in [*ids, event]}
        for gain in (low, high):
            alternate = model | {"parameters": model["parameters"] | {name: gain}}
            maximum = max(
                float(np.max(abs(v - predictions[k][target])))
                for k in ids
                for target, v in engine.predict(alternate, rows[k]).items()
            )
            forecast = engine.predict(alternate, rows[event])
            bounds.append(
                {
                    "gain": gain,
                    "maximum_change_on_fit": maximum,
                    "insulin_peak_on_infusion": float(np.max(forecast["I"])),
                }
            )
        results[arm] = {
            "fit": key,
            "fit_sha256": receipt["artifact_sha256"],
            "fitted_gain": model["parameters"][name],
            "fitted_peak": float(np.max(predictions[event]["I"])),
            "bounds": bounds,
        }
    return sealed_write(
        root / "infusion-gain-audit.json",
        {
            "choices_sha256": choices["artifact_sha256"],
            "event": event,
            "fit_events": ids,
            "observed_peak": float(np.max(rows[event]["targets"]["I"])),
            "arms": results,
            "affects_model_selection": False,
            "optimizer_calls": 0,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.DEFAULT)
    print(audit(parser.parse_args().root)["artifact_sha256"])
