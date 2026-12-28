"""A self-contained artificial sensor question. No research archive needed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import protocol, report


def inputs() -> dict:
    """A signed linear calibration and a competing quadratic trajectory."""
    a = np.linspace(-1, 1, 12)
    b = np.linspace(-1, 1, 24)

    def trace(label: str, values: np.ndarray, predicted: np.ndarray) -> dict:
        return {
            "label": label,
            "pilot": values[:, None].tolist(),
            "positions": predicted[:, None].tolist(),
        }

    return {
        "forecast_sha256": "0" * 64,
        "role": "signed storage",
        "sensor": "probe",
        "link": "unique_supported",
        "positions": [f"site_{k}" for k in range(len(b))],
        "pilot_ids": [f"cal_{k}" for k in range(len(a))],
        "pilot_readings": (3 - 2 * a).tolist(),
        "proposed": trace("state", a, b),
        "rivals": [trace("proxy", a**2, b**2)],
        "tolerance": 0.2,
        "sd": 0.1,
        "repeats": 2,
        "posterior_threshold": 0.95,
        "target_power": 0.9,
        "alpha": 0.05,
        "alternatives": [1, 2, 4],
        "outside_mass": 0.01,
    }


def run(dest: Path, verify: bool = False) -> dict:
    q = inputs()
    report.publish(dest, {"question.json": json.dumps(q, indent=2) + "\n"}, verify)
    question = dest / "question.json"
    root = dest / "decision"
    plan = protocol.run(root, question, verify=verify)
    if plan["status"] != "planned":
        raise ValueError("Example plan withheld")
    x = np.array(q["proposed"]["positions"])[:, 0]
    eps = np.random.default_rng(4).normal(0, q["sd"], (q["repeats"], len(x)))
    receipt = {
        "positions": q["positions"],
        "plan_sha256": plan["plan"],
        "readings": (3 - 2 * x + eps).tolist(),
        "sensor": q["sensor"],
    }
    report.publish(
        dest, {"measurement.json": json.dumps(receipt, indent=2) + "\n"}, verify
    )
    return {
        "design": plan,
        "decision": protocol.run(
            root,
            question,
            measurement=dest / "measurement.json",
            pin=plan["plan"],
            verify=verify,
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    print(json.dumps(run(**vars(p.parse_args())), sort_keys=True))


if __name__ == "__main__":
    main()
