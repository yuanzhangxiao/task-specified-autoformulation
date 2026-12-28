"""Contrasts on schedules with common starts and just one changed signal."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from scripts.feedback_paths import integrate, public

from . import calibrate, channels


@dataclass(frozen=True)
class Pair:
    i: int
    j: int
    driver: str

    def difference(self, x) -> np.ndarray:
        return x[self.i] - x[self.j]


def design(b: public.Brief, rows: list[dict]) -> list[Pair]:
    """Use exactly one representative of identical starts and input schedules."""
    requests = {}
    for i, r in enumerate(rows):
        ask = integrate.inputs(r)
        requests.setdefault(channels.schedule_key(ask), (i, ask))
    names = {v: k for k, v in b.keys.items() if k in b.u}
    groups = defaultdict(list)
    for i, data in requests.values():
        signals = data["inputs"] | data["auxiliaries"] | data["covariates"]
        for name, k in names.items():
            ref = {
                "time": data["time"],
                "initial": data["initial"],
                "others": {s: v for s, v in signals.items() if s != name},
            }
            groups[k, channels.schedule_key(ref)].append(i)
    return sorted(
        (
            Pair(i, j, k)
            for (k, _), group in groups.items()
            for i, j in combinations(group, 2)
        ),
        key=lambda p: (p.driver, p.i, p.j),
    )


def clock(d: calibrate.Events, y: np.ndarray, rows: list[dict]) -> dict:
    """Mean level at the same time across retained groups. No input signal."""
    if any(r["time"] != rows[0]["time"] for r in rows):
        return {"status": "different_clocks"}
    if not d.divisor(y)[1]:
        return {"status": "constant_sensor"}
    if len(set(d.groups)) < 2:
        return {"status": "no_independent_group"}
    labels = np.array(d.groups)
    v = y.reshape(len(labels), -1)
    pred = np.empty_like(v, dtype=float)
    for k in sorted(set(d.groups)):
        keep = labels != k
        a = v[keep]
        pred[~keep] = a[0] + np.mean(a - a[0], axis=0)
    return {
        "status": "estimated",
        "prediction": pred.ravel().tolist(),
        **d.score(y, pred.ravel()),
    }


def contrast(
    d: calibrate.Events, y: np.ndarray, x: dict[str, np.ndarray], pairs: list[Pair]
) -> dict:
    """Predict sensor changes with calibration estimated away from both events."""
    if not pairs:
        return {"status": "no_matched_commands"}
    if not x:
        return {"status": "no_coordinate"}
    if len(set(d.groups)) < 3:
        return {"status": "no_remaining_group"}
    idx = np.cumsum(d.lengths)[:-1]
    slices = np.split(y, idx)
    by_name = {k: np.split(z, idx) for k, z in x.items()}
    unit, variance = d.divisor(y)
    if not variance:
        return {"status": "constant_sensor"}
    records = []
    for p in pairs:
        ok = (d.group != d.groups[p.i]) & (d.group != d.groups[p.j])
        fits = [
            calibrate.estimate(k, z[ok], y[ok], d.weight[ok], False)
            for k, z in sorted(x.items())
        ]
        winner, tied = calibrate.choose(fits)
        diff = p.difference(slices) / unit
        amp = float(np.mean(diff**2))
        errors = {}
        for f in fits:
            forecast = p.difference(by_name[f.coordinate]) * f.gain / unit
            errors[f.coordinate] = float(np.mean((diff - forecast) ** 2))
        if not np.isfinite([amp, *errors.values()]).all():
            raise ArithmeticError("Unrepresentable pair comparison")
        records.append(
            {
                "i": p.i,
                "j": p.j,
                "driver": p.driver,
                "power": amp,
                "coordinate": winner.coordinate,
                "gain": winner.gain,
                "tied": tied,
                "errors": errors,
            }
        )
    level = sum(q["power"] for q in records)
    details = {
        "pairs": records,
        "scale": unit,
        "rms_over_sd": float(np.sqrt(level / variance / len(pairs))),
    }
    if not level:
        return {"status": "no_measured_difference", **details}
    return {
        "status": "estimated",
        "ratio": sum(q["errors"][q["coordinate"]] for q in records) / level,
        "fixed": {k: sum(q["errors"][k] for q in records) / level for k in sorted(x)},
        "low_tied": sum(min(q["errors"][k] for k in q["tied"]) for q in records)
        / level,
        "high_tied": sum(max(q["errors"][k] for k in q["tied"]) for q in records)
        / level,
        **details,
    }
