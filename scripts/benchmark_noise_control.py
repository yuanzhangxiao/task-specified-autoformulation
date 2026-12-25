"""Vary sensor precision on fixed synthetic designs with the existing assessor.

The generator and scoring key stay outside the registered public experiment.
No real benchmark, validation outcomes, or test measurements are required.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, content_sha256
from scripts import benchmark_observations as sensors
from scripts.constructed_assessment import task
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.ordered_assessment import storage
from scripts.probabilistic_assessment import registered
from scripts.probabilistic_assessment.__main__ import bind

LAWS = {
    "none": (0.0, 0.0),
    "current": (1.0, 0.0),
    "memory": (0.0, 1.0),
    "weak_memory": (0.0, 0.02),
}
PERCENTAGES = (1, 5, 10)
SEED = 674128
REPLICATES = 64
DELTA = 0.01
SCALE = 0.10
REFERENCE = 1.0
RULE = "reserve"


def schedules(panel: str) -> np.ndarray:
    """Eight matched pulse comparisons with different backgrounds and return times."""
    if panel not in ("A", "B"):
        raise ValueError("Unknown panel")
    shift = int(panel == "B")
    x = np.zeros((16, 2, 41))
    for i in range(8):
        start = 2 + (3 * i + shift) % 10
        stop = start + 7 + (5 * i + 3 * shift) % 13
        x[2 * i + 1, 0, start:stop] = (-1) ** (i + shift) * (0.4 + 0.08 * i)
        x[2 * i : 2 * i + 2, 1, 1:] = (2 * i - 7 + 0.5 * shift) / 10
    return x


def design(percent: int) -> dict:
    """Use the same public question, priors and schedules for every law and repeat."""
    if percent not in PERCENTAGES:
        raise ValueError(
            "The probabilistic assessment requires positive measurement SD"
        )
    return {
        "statement": "current_only",
        "background": "",
        "assumptions": {
            "inputs": "exact_held",
            "preparation": "common_exact",
            "noise": "independent_gaussian",
            "assessment": "independent_events",
        },
        "prior": {"masses": [1 / 3] * 3, "delta": DELTA, "scale": SCALE},
        "experiment": {
            "time": (np.arange(41) / 5).tolist(),
            "query": 0,
            "sd": REFERENCE * (percent / 100),
            "a": {"x": schedules("A").tolist()},
            "b": {"x": schedules("B").tolist()},
        },
    }


def clean(panel: str, law: str) -> np.ndarray:
    """Exact response with common zero start to two held inputs u and w."""
    x = schedules(panel)
    a, b = LAWS[law]
    drive = x[:, 1] + b * x[:, 0]
    state = np.zeros_like(drive)
    for i in range(drive.shape[1] - 1):
        state[:, i + 1] = drive[:, i] + (state[:, i] - drive[:, i]) * np.exp(-0.2)
    return state + a * x[:, 0]


def observations(panel: str, draw: sensors.Draw) -> dict:
    """Draw new post-start observations only at the appropriate stage."""
    return {
        "y": [
            draw.measure(
                row, reference_sd=REFERENCE, panel=panel, event=str(i), channel="y"
            ).tolist()
            for i, row in enumerate(clean(panel, draw.system))
        ]
    }


def truth(law: str) -> float:
    """Score with the actual disjoint pairs, independently of assessor projections."""
    on = schedules("B")[1::2, 0, :] != 0
    after = np.logical_or.accumulate(on, axis=1) & ~on
    y = clean("B", law)
    diff = y[1::2] - y[::2]
    return max(float(np.sqrt(np.mean(diff[mask] ** 2))) for mask in (on, after))


def _assess(folder: Path, draw: sensors.Draw) -> dict:
    """Register before measuring A and seal forecasts before measuring B."""
    trial = folder / "assessment"
    path, a, b = (folder / name for name in ("design.json", "a.json", "b.json"))
    storage.export(path, design(draw.percent))
    start = registered.run("register", path, trial, rule=RULE)
    storage.export(a, observations("A", draw))
    issued = registered.run("issue", path, trial, start["registered"], a, rule=RULE)
    storage.export(b, observations("B", draw))
    result = registered.run(
        "assess", path, trial, start["registered"], a, issued["issued"], b, rule=RULE
    )
    decision = result["decision"]
    return {
        "result": result["result"],
        "depth": decision["depth"],
        "posterior": decision["class_probabilities"],
        "size": result["b_magnitude"],
    }


def _case(job: tuple[Path, str, sensors.Draw]) -> dict:
    root, plan, draw = job
    folder = root / "runs" / content_sha256(asdict(draw))
    with _lock(folder):
        key = content_sha256([plan, asdict(draw)])
        data = locks.stage(folder, "scored", key, lambda: _assess(folder, draw))
        if ids.sha(folder / "assessment" / "assessment.json") != data["result"]:
            raise ValueError("Changed assessment receipt")
    return {
        "law": draw.system,
        "percent": draw.percent,
        "repeat": draw.replicate,
        **data,
    }


def summarize(rows: list[dict]) -> dict:
    """Separate formal challenges, probability scores and interval coverage."""
    report = []
    for law, (a, b) in LAWS.items():
        size = truth(law)
        for level in PERCENTAGES:
            subset = [x for x in rows if x["law"] == law and x["percent"] == level]
            if not subset:
                continue
            effect = [x["posterior"]["effect"] for x in subset]
            memory = [x["posterior"]["history"] for x in subset]
            intervals = [x["size"] for x in subset]
            if any(p is None for p in effect + memory) or any(
                i is None for i in intervals
            ):
                raise ValueError("Missing planned comparison")
            report.append(
                {
                    "law": law,
                    "percent": level,
                    "n": len(subset),
                    "effect_detected": sum(x["depth"] >= 1 for x in subset),
                    "memory_detected": sum(x["depth"] == 2 for x in subset),
                    "mean_p_effect": float(np.mean(effect)),
                    "mean_p_memory": float(np.mean(memory)),
                    "effect_brier": float(
                        np.mean((np.asarray(effect) - int(bool(a or b))) ** 2)
                    ),
                    "memory_brier": float(
                        np.mean((np.asarray(memory) - int(bool(b))) ** 2)
                    ),
                    "true_b_max_rms": size,
                    "covered": sum(
                        i["lower"] <= size
                        and (i["upper"] is None or size <= i["upper"])
                        for i in intervals
                    ),
                    "above_delta": sum(i["evidence"] == "above" for i in intervals),
                    "at_or_below_delta": sum(
                        i["evidence"] == "at_or_below" for i in intervals
                    ),
                    "size_unresolved": sum(
                        i["evidence"] not in ("above", "at_or_below") for i in intervals
                    ),
                }
            )
    return {"assessments": len(rows), "by_condition": report}


def run(output: Path, repeats: int, workers: int = 1) -> dict:
    """Pin the sensor and assessment implementations before enumerating the cases."""
    if type(repeats) is not int or not 1 <= repeats <= REPLICATES:
        raise ValueError("Invalid repeat count")
    with _lock(output):
        plan = bind(
            output,
            task.settings(),
            {
                "seed": SEED,
                "repeats": repeats,
                "rule": RULE,
                "laws": LAWS,
                "designs": [content_sha256(design(p)) for p in PERCENTAGES],
                "simulator": ids.sha(Path(__file__)),
                "measurement": ids.sha(Path(sensors.__file__)),
            },
            extra=("registered", "sequential", "reserve"),
        )
        jobs = [
            (output, plan, sensors.Draw(law, SEED, i, level))
            for law in LAWS
            for level in PERCENTAGES
            for i in range(repeats)
        ]
        rows = storage.parallel(_case, jobs, workers)
        summary = summarize(rows)
        storage.export(output / "cases.json", {"plan": plan, "rows": rows})
        storage.export(output / "summary.json", summary)
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=REPLICATES)
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.repeats, args.workers), indent=2))


if __name__ == "__main__":
    main()
