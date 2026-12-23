"""Full precision flat files for the held-out test review."""

from __future__ import annotations

from collections import defaultdict

from scripts.formal_tasks.report import _csv, _json


def _features(key: dict, criteria: dict):
    for group, value in criteria["groups"].items():
        for label in value["checks"]:
            check = criteria["checks"][label]
            yield {
                **key,
                "feature": group,
                "check": label,
                "feature_passed": not value["missed"],
                "passed": check["ok"],
                "observed": check["observed"],
                "predicted": check["predicted"],
                "absolute_tolerance": check.get("tolerance"),
                "minimum_ratio": None if "tolerance" in check else 0.5,
                "maximum_ratio": None if "tolerance" in check else 2.0,
            }


def _signals(key: dict, schedule: dict):
    for field in ("inputs", "auxiliaries"):
        for label, curve in schedule[field].items():
            for time, value in zip(schedule["time"], curve, strict=True):
                yield {
                    **key,
                    "role": field,
                    "signal": label,
                    "time": time,
                    "value": value,
                }


def _target_rows(rows: dict, event: dict, target: str, key: dict, sd: float):
    time = event["schedule"]["time"]
    obs = event["observed"][target]
    pred = event["predicted"][target]
    j = max(range(1, len(time)), key=lambda i: abs(obs[i] - pred[i]))
    rows["targets"].append(
        {
            **key,
            "training_sd": sd,
            "start_error": event["start_error"][target],
            "rmse": event["rmse"][target],
            "nmse": event["per_target"][target],
            "worst_time": time[j],
            "observed_there": obs[j],
            "predicted_there": pred[j],
        }
    )
    rows["features"].extend(_features(key, event["criteria"][target]))
    rows["forecasts"].extend(
        {
            **key,
            "time": t,
            "scored": i > 0,
            "observed": y,
            "predicted": p,
            "error": p - y,
        }
        for i, (t, y, p) in enumerate(zip(time, obs, pred, strict=True))
    )


def _json_lists(data: dict):
    return {k: _json(v) if isinstance(v, list) else v for k, v in data.items()}


def _pulse(rows: dict, n: str, records: dict) -> None:
    fields = (
        "time",
        "input",
        "observed",
        "predicted",
        "observed_off",
        "observed_on",
        "predicted_off",
        "predicted_on",
    )
    for split, value in records.items():
        base = {"variant": n, "active_split": split, "reference_split": "train"}
        rows["supplement"].append({**base, **_json_lists(value["metric"])})
        series = zip(*(value[k] for k in fields), strict=True)
        for t in series:
            rows["supplement_series"].append(
                {**base, **dict(zip(fields, t, strict=True))}
            )


def entries(data: dict) -> dict[str, str]:
    """Export one row for each applicable comparison without dropping small effects."""
    rows = defaultdict(list)
    for name, c in data["cases"].items():
        m = data["models"][name]
        keys = {"variant": name, "panel": c["panel"]}
        row = {
            **keys,
            **{
                k: c[k]
                for k in (
                    "label",
                    "presentation",
                    "source",
                    "interface",
                    "paths",
                    "conclusion",
                )
            },
            "model": m["model"],
            "states": len(m["equations"]["states"]),
            "events": len(c["events"]),
            "targets": len(c["targets"]),
            "train_nmse": c["train"],
            "validation_nmse": c["validation"],
            "test_nmse": c["test"],
            "worst_event_nmse": c["counts"]["worst_event"],
        }
        for metric, k in (
            ("feature", "complete"),
            ("criterion", "individual"),
            ("response", "contrasts"),
        ):
            row[metric + "_passed"], row[metric + "_checked"] = c["counts"][k]
        rows["variants"].append(row)
        units = {p["name"]: p["unit"] for p in c["formal"]["channels"]}
        for i, e in enumerate(c["events"]):
            base = {"variant": name, "event": e["event"]}
            sch = e["schedule"]
            rows["events"].append(
                {
                    **base,
                    "protocol": e["protocol"],
                    "model": e["model"],
                    "fallback": e["fallback"],
                    "status": e["status"],
                    "event_nmse": e["nmse"],
                    "scored_per_target": len(sch["time"]) - 1,
                    "grid_gap_sd": m["grid_gap_sd"][i],
                    "alternate_gap_sd": m["alternate_gap_sd"][i],
                    "initial": _json(sch["initial"]),
                    "covariates": _json(sch["covariates"]),
                    **{
                        f"{split}_{k}": val
                        for split, flags in e["overlap"].items()
                        for k, val in flags.items()
                    },
                }
            )
            rows["signals"].extend(_signals(base, sch))
            for y in c["targets"]:
                key = {**base, "target": y, "unit": units[y]}
                _target_rows(rows, e, y, key, c["scales"][y])
        for pair in c["contrasts"]["pairs"]:
            rows["responses"].append({"variant": name, **_json_lists(pair)})
        if name in data["pulses"]:
            _pulse(rows, name, data["pulses"][name])
    for dim, groups in data["counts"]["groups"].items():
        rows["groups"].extend(
            {"by": dim, "group": key, **_json_lists(values)}
            for key, values in groups.items()
        )
    return {k + ".csv": _csv(values) for k, values in rows.items()}
