"""A supplementary difference of two fixed rollouts, with a training reference."""

from __future__ import annotations

from math import isclose
from statistics import fmean

from scripts.formal_evaluation import diagnostics


def _single(options: list, what: str):
    if len(options) != 1:
        raise ValueError(f"Expected one {what}, obtained {len(options)}")
    return options[0]


def _starts(row: dict) -> tuple:
    return (
        row["time"],
        row["covariates"],
        *(
            {k: v[0] for k, v in row[r].items()}
            for r in ("inputs", "targets", "auxiliaries")
        ),
    )


def paired(
    fixed: list[dict],
    other: list[dict],
    driver: str,
    target: str,
    scales: dict,
    order: list[str],
) -> dict:
    """Require a unique active event and an exactly matched inactive design."""
    on = _single([e for e in other if any(e["row"]["inputs"][driver])], "active input")
    active = on["row"]
    off = _single(
        [
            e
            for e in fixed
            if not any(e["row"]["inputs"][driver])
            and _starts(e["row"]) == _starts(active)
            and all(
                e["row"]["inputs"][k] == x
                for k, x in active["inputs"].items()
                if k != driver
            )
        ],
        "matched inactive reference",
    )
    if off["model"] != on["model"] or off["fallback"] or on["fallback"]:
        raise ValueError(
            "Cross-split diagnostic requires the very same fitted equation"
        )
    rows = [part["row"] for part in (off, on)]
    curves = [part["predicted"] for part in (off, on)]
    result = diagnostics.measure(rows, curves, scales, order)
    cell = _single(
        [
            p
            for p in result["contrasts"]["pairs"]
            if p["driver"] == driver and p["target"] == target
        ],
        "registered response",
    )
    time = active["time"]
    y0, y1 = [e["targets"][target] for e in rows]
    p0, p1 = [c[target] for c in curves]
    obs = [a - b for a, b in zip(y1, y0, strict=True)]
    pred = [a - b for a, b in zip(p1, p0, strict=True)]
    delta = [p - y for p, y in zip(pred, obs, strict=True)]
    start = cell["start"]
    peak = max(range(start, len(time)), key=lambda j: abs(obs[j]))
    if not (
        cell["off"] == rows[0]["trajectory_id"]
        and cell["on"] == rows[1]["trajectory_id"]
        and cell["observed"] == obs[peak]
        and cell["predicted"] == pred[peak]
        and cell["peak_time"] == time[peak]
        and isclose(
            cell["rmse"], fmean(x * x for x in delta[start:]) ** 0.5, rel_tol=1e-12
        )
    ):
        raise ValueError("Response orientation or denominator differs")
    return {
        # Per-pair flags assigning rare-input support depend on the reference pool.
        # That pool here is diagnostic only.
        "metric": {k: v for k, v in cell.items() if k != "mandatory"}
        | {
            "error_at_peak": delta[peak],
            "observed_off": y0[peak],
            "observed_on": y1[peak],
            "predicted_off": p0[peak],
            "predicted_on": p1[peak],
        },
        "time": time,
        "observed": obs,
        "predicted": pred,
        "input": active["inputs"][driver],
        "observed_off": y0,
        "predicted_off": p0,
        "observed_on": y1,
        "predicted_on": p1,
    }


def _zip(rows: list[dict], report: dict) -> list[dict]:
    samples = []
    for row, event in zip(rows, report["events"], strict=True):
        if event["event"] != row["trajectory_id"]:
            raise ValueError("Changed response roster")
        samples.append(
            {"row": row, **{k: event[k] for k in ("predicted", "model", "fallback")}}
        )
    return samples


def pulse(formal: dict, train: list, test: list, training: dict, heldout: dict) -> dict:
    """Apply the prespecified T2 comparison in declared order across masked views."""
    meal, driver = [
        x["name"] for x in formal["channels"] if x["role"] == "external_inputs"
    ]
    order = heldout["diagnostics"]["targets"]
    target = order[1]
    fixed = _zip(train, training)
    new = _zip(test, heldout)
    result = {
        k: paired(fixed, values, driver, target, heldout["scales"], order)
        for k, values in (("training", fixed), ("test", new))
    }
    off = result["test"]["metric"]["off"]
    ref = _single([r for r in train if r["trajectory_id"] == off], "training reference")
    clock, signal = ref["time"], ref["inputs"][meal]
    dose = sum(
        (clock[i] - clock[i - 1]) * (signal[i] + signal[i - 1]) / 2
        for i in range(1, len(clock))
    )
    if (
        off != result["training"]["metric"]["off"]
        or not isclose(dose, 90)
        or any(
            p["driver"] == driver for p in heldout["diagnostics"]["contrasts"]["pairs"]
        )
    ):
        raise ValueError("Different supplementary design")
    return result
