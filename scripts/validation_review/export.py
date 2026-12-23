"""Tabular views of the fixed scores. No additional acceptance rule."""

from __future__ import annotations

from collections import defaultdict

from scripts.formal_tasks.report import _csv, _json


def _ratio(key: str, counts: list) -> dict:
    return {key + "_passed": counts[0], key + "_checked": counts[1]}


def tables(cases: dict, models: dict) -> dict[str, str]:
    """Include every forecast, each applicable feature and the denominator."""
    rows = defaultdict(list)
    for name, case in cases.items():
        counts, events, model = case["counts"], case["events"], models[name]
        base = {"variant": name, "panel": case["panel"]}
        rows["variants"].append(
            {
                **base,
                "validation_panel": case["validation_panel"],
                "interface": case["interface"],
                "model": model["model"],
                "states": len(model["equations"]["states"]),
                "train_events": case["train_events"],
                "validation_events": len(events),
                "targets": len(case["targets"]),
                "training_nmse": case["train"],
                "validation_nmse": case["val"],
                "worst_event_nmse": counts["worst_event"],
                **_ratio("feature", counts["complete"]),
                **_ratio("criterion", counts["individual"]),
                **_ratio("contrast", counts["contrasts"]),
                "paths": case["paths"],
                "scientific_conclusion": case["conclusion"],
            }
        )
        units = {c["name"]: c["unit"] for c in case["formal"]["channels"]}
        for i, e in enumerate(events):
            key = {**base, "event": e["event"]}
            time = e["schedule"]["time"]
            rows["events"].append(
                {
                    **key,
                    "model": e["model"],
                    "status": e["status"],
                    "fallback": e["fallback"],
                    "validation_nmse": e["nmse"],
                    "samples_per_target": len(time),
                    "same_request_in_training": e["seen_schedule"],
                    "same_clock_inputs_in_training": e["seen_inputs"],
                    "grid_gap_sd": model["grid_gap_sd"][i],
                    "alternate_gap_sd": model["alternate_gap_sd"][i],
                }
            )
            for label in case["targets"]:
                target = {**key, "target": label, "unit": units[label]}
                rows["targets"].append(
                    {
                        **target,
                        "training_sd": case["scales"][label],
                        "start_error": e["start_error"][label],
                        "rmse": e["rmse"][label],
                        "nmse": e["per_target"][label],
                        "target_mean_nmse": case["per_target"][label],
                    }
                )
                checks = e["criteria"][label]
                for group, item in checks["groups"].items():
                    for component in item["checks"]:
                        x = checks["checks"][component]
                        rows["features"].append(
                            {
                                **key,
                                "target": label,
                                "feature": group,
                                "component": component,
                                "feature_passed": not item["missed"],
                                "component_passed": x["ok"],
                                "observed": x["observed"],
                                "predicted": x["predicted"],
                                "absolute_tolerance": x.get("tolerance"),
                                "min_ratio": None if "tolerance" in x else 0.5,
                                "max_ratio": None if "tolerance" in x else 2.0,
                            }
                        )
                curves = zip(
                    time, e["observed"][label], e["predicted"][label], strict=True
                )
                for j, (t, y, p) in enumerate(curves):
                    rows["forecasts"].append(
                        {
                            **target,
                            "time": t,
                            "scored": j > 0,
                            "observed": y,
                            "predicted": p,
                            "error": p - y,
                        }
                    )
        for driver, v in case["contrasts"]["inputs"].items():
            rows["inputs"].append(
                {
                    **base,
                    "driver": driver,
                    "status": v["status"],
                    "varying_events": _json(v["varying_ids"]),
                    "output_comparisons": sum(
                        p["driver"] == driver for p in case["contrasts"]["pairs"]
                    ),
                }
            )
        for p in case["contrasts"]["pairs"]:
            rows["responses"].append(
                {
                    **base,
                    **{k: _json(v) if isinstance(v, list) else v for k, v in p.items()},
                }
            )
    return {k + ".csv": _csv(v) for k, v in rows.items()}
