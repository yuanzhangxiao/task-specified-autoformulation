"""Independent scoring after two fixed public-constructor forecasts are received."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean, median

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_choice import intervals, policy
from scripts.graph_release import locks

from . import fixture

ARMS = {"default": policy, "intervals": intervals}


def _item(q: dict, record: dict) -> dict:
    """Only the issued route contributes. Preserve its failure and warning flags."""
    if content_hash(q) != record["design"]:
        raise ValueError("Forecast order or request mismatch")
    method = record["methods"]["selected"]
    chosen = record["attempts"][method]
    meta = {
        "method": method,
        "status": chosen["status"],
        "warnings": chosen.get("warnings", []),
        "parent_fallback": record["parent_fallback"],
        "interval_fallback": record.get("interval_fallback", False),
    }
    if chosen["status"] != "forecast":
        return meta
    observed = chosen["predicted"]
    if set(observed) != set(q["initial"]):
        raise ValueError("Wrong output channels")
    name = next(iter(q["initial"]))
    y = observed[name]
    if not (
        isinstance(y, list)
        and len(y) == len(q["time"])
        and all(type(v) in (float, int) and np.isfinite(v) for v in y)
    ):
        raise ValueError("Malformed prediction")
    return meta | {"curve": y, "start_gap": abs(y[0] - q["initial"][name])}


def read(path: Path, digest: str, arm: str, requests: list[dict]):
    data = sealed_read(path)
    raw = fixture.sha(path)
    if digest not in {data["artifact_sha256"], raw}:
        raise ValueError("Wrong submitted digest")
    if (
        data["requests"] != content_hash(requests)
        or data["code"] != content_hash(ARMS[arm].identity())
        or len(data["forecasts"]) != len(requests)
        or ("interval_review" in data) != (arm == "intervals")
    ):
        raise ValueError("Incompatible submitted policy or coverage")
    return {
        "file": raw,
        "seal": data["artifact_sha256"],
        "code": data["code"],
        "choice": data["choice"],
        "earlier_choice": data.get("earlier_choice"),
        "reason": data.get("interval_review", {}).get("reason"),
        "records": [
            _item(q, r) for q, r in zip(requests, data["forecasts"], strict=True)
        ],
    }


def _reference(spec):
    primary = fixture.integrate(spec)
    other = fixture.integrate(spec, method="Radau")
    gap = float(np.max(np.abs(np.subtract(primary, other))))
    if gap > 1e-8 or not np.isfinite(gap):
        raise ValueError("Reference integrations disagree")
    return {"reference": primary, "max_solver_difference": gap}


def summarize(forecasts: dict, answers: list, variance: float):
    """Equal weight per request. A missing prediction withholds the overall mean."""
    if not variance > 0 or not np.isfinite(variance) or not answers:
        raise ValueError("Need finite nonzero training variance and held responses")
    result = {}
    for arm in ARMS:
        rows = []
        for pred, answer in zip(forecasts[arm]["records"], answers, strict=True):
            loss = None
            if pred["status"] == "forecast":
                if len(pred["curve"]) != len(answer["reference"]):
                    raise ValueError("Mismatched output grid")
                delta = np.subtract(pred["curve"][1:], answer["reference"][1:])
                loss = float(np.mean(delta * delta) / variance)
                if not np.isfinite(loss):
                    raise ValueError("Invalid squared error")
            rows.append(
                {k: v for k, v in pred.items() if k != "curve"} | {"nmse": loss}
            )
        finite = [t["nmse"] for t in rows if t["nmse"] is not None]
        result[arm] = {
            "records": rows,
            "covered": len(finite),
            "expected": len(rows),
            "mean": fmean(finite) if len(finite) == len(rows) else None,
            "median_scored": median(finite) if finite else None,
            "worst_scored": max(finite, default=None),
            "max_start_gap": max(
                (t["start_gap"] for t in rows if "start_gap" in t), default=None
            ),
        }
    result["intervals_minus_default"] = [
        b["nmse"] - a["nmse"] if None not in (a["nmse"], b["nmse"]) else None
        for a, b in zip(
            result["default"]["records"], result["intervals"]["records"], strict=True
        )
    ]
    return result


def score(root: Path, files: dict) -> dict:
    """The paired lock must exist before the first future integration."""
    if set(files) != set(ARMS):
        raise ValueError("Both forecasts required")
    manifest, rows, requests = fixture.check(root)
    submissions = {a: read(*files[a], a, requests) for a in ARMS}
    if submissions["intervals"]["earlier_choice"] != submissions["default"]["choice"]:
        raise ValueError("Interval option has a different original decision")
    root = root / "evaluation"
    with _lock(root):
        pin = locks.pin(
            root,
            {"manifest": manifest["artifact_sha256"], "submissions": submissions},
            {"generator": fixture.identity(), "scorer": fixture.sha(Path(__file__))},
        )
        answers = []
        for i, spec in enumerate(fixture.REQUESTS):
            key = content_hash([pin, i, requests[i]])
            answers.append(
                locks.stage(root, f"answer-{i}", key, lambda s=spec: _reference(s))
            )
        var = float(np.var([y for row in rows for y in row["targets"]["reading"]]))
        return sealed_write(
            root / "scores.json",
            {
                "plan": pin,
                "training_variance": var,
                "answers": content_hash(answers),
                "max_solver_difference": max(
                    item["max_solver_difference"] for item in answers
                ),
                **summarize(submissions, answers, var),
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    for arm in ARMS:
        cli.add_argument("--" + arm, nargs=2, required=True, metavar=("FILE", "DIGEST"))
    a = cli.parse_args()
    paths = {k: (Path(getattr(a, k)[0]), getattr(a, k)[1]) for k in ARMS}
    print(score(a.root, paths))
