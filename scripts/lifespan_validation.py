"""Retrospective transfer of frozen incidence curves to two pooled registries.

The archived CI5plus panel retains rates at ages 55-69 only. It contains no
denominators for computing new count likelihoods. Report equally weighted
percentage errors. The secondary diagnostic uses the first rate to calibrate
a single multiplier separately in each population and scores the other two.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from autoformalism.staged_topology import content_hash
from scripts.fit_public_age_proposals import _save_once

POPULATIONS = ("Canada-pooled", "Israel-pooled")
AGES = ["55-59", "60-64", "65-69"]


def _vector(values, size: int) -> np.ndarray:
    """Expect positive group means per 100,000 person-years."""
    r = np.asarray(values)
    if (
        r.shape != (size,)
        or r.dtype.kind not in "fiu"
        or not np.isfinite(r).all()
        or (r <= 0).any()
    ):
        raise ValueError(f"Expected {size} positive finite rates")
    return r.astype(float)


def _panel(archive: dict) -> dict[str, np.ndarray]:
    """Extract only pooled observations, verifying repeated copies agree."""
    panel = {}
    try:
        for row in archive["families"].values():
            for key in POPULATIONS:
                cells = row["84"]["transfer"][key]
                for mode in ("fixed", "calibrated"):
                    rates = _vector(cells[mode]["observed"], 3)
                    if not np.array_equal(panel.setdefault(key, rates), rates):
                        raise ValueError("Inconsistent archived observations")
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("Incomplete archived observations") from exc
    if not panel:
        raise ValueError("Empty archive")
    return panel


def _errors(predicted: np.ndarray, observed: np.ndarray) -> dict:
    pct = (predicted / observed - 1) * 100
    if not np.isfinite(pct).all():
        raise ValueError("Nonfinite transfer error")
    return {
        "predicted": predicted.tolist(),
        "observed": observed.tolist(),
        "signed_pct": pct.tolist(),
        "mape": float(np.mean(np.abs(pct))),
    }


def _score(rates: np.ndarray, panel: dict[str, np.ndarray]) -> dict:
    pred = rates[11:14]
    rows = {}
    for key, observed in panel.items():
        factor = float(observed[0] / pred[0])
        rows[key] = {
            "fixed": _errors(pred, observed),
            "factor": factor,
            "fixed_60_69": _errors(pred[1:], observed[1:]),
            "scaled_60_69": _errors(factor * pred[1:], observed[1:]),
        }

    def mean(mode: str) -> float:
        return float(np.mean([rec[mode]["mape"] for rec in rows.values()]))

    return {
        "mape": mean("fixed"),
        "fixed_60_69_mape": mean("fixed_60_69"),
        "scaled_60_69_mape": mean("scaled_60_69"),
        "populations": rows,
    }


def validate(rates: list[float] | np.ndarray, source: Path) -> dict:
    """Score one frozen 18-group prediction without modifying it."""
    return _score(_vector(rates, 18), _panel(json.loads(source.read_bytes())))


def run(predictions: dict, source: Path, folder: Path) -> dict:
    """Lock the complete roster before opening population observations."""
    if not isinstance(predictions, dict) or not predictions:
        raise ValueError("Expected a nonempty mapping of labels to 18 rates")
    if not all(isinstance(k, str) and k.strip() for k in predictions):
        raise ValueError("Model labels must be nonempty strings")
    curves = {name: _vector(rates, 18) for name, rates in predictions.items()}
    lock = {
        "rates": {name: rates.tolist() for name, rates in curves.items()},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "primary": "Equal-weight MAPE over all six 2008-2017 pooled rates",
        "secondary": "One multiplier per population from 55-59, score 60-69",
        "ages": AGES,
        "populations": list(POPULATIONS),
    }
    _save_once(folder / "locked.json", lock)
    raw = source.read_bytes()
    panel = _panel(json.loads(raw))
    result = {
        "lock_sha256": content_hash(lock),
        "archive_sha256": hashlib.sha256(raw).hexdigest(),
        "models": {name: _score(rates, panel) for name, rates in curves.items()},
    }
    _save_once(folder / "results.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path, help="JSON mapping of labels to 18 rates")
    p.add_argument("source", type=Path, help="CI5plus pilot final/results.json")
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    report = run(json.loads(args.predictions.read_bytes()), args.source, args.folder)
    print(json.dumps({k: v["mape"] for k, v in report["models"].items()}, indent=2))


if __name__ == "__main__":
    main()
