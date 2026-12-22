"""Compare extrema on the observed clock, using physical time and channel scales."""

from __future__ import annotations

from collections import Counter

import numpy as np

from autoformalism.research.double_peak import pair
from autoformalism.research.fitting_features import _floor
from scripts.coupled_revision import review


def _window(t: np.ndarray, i: int, width: float) -> float:
    """A timing tolerance cannot resolve the observed extremum to less than one step."""
    return float(max(t[i] - t[i - 1], t[i + 1] - t[i], width))


def trace(time, measured, simulated, sd: float) -> dict:
    """Return one success flag per identifiable feature, keeping both polarities."""
    t, y, p = (np.asarray(a, dtype=float) for a in (time, measured, simulated))
    if (
        t.ndim != 1
        or len(t) < 2
        or not t.shape == y.shape == p.shape
        or not np.isfinite([t, y, p]).all()
        or not np.all(np.diff(t) > 0)
        or not np.isfinite(sd)
        or sd <= 0
    ):
        raise ValueError("Expected aligned finite series, increasing times and a scale")
    floor = _floor(t, y, sd)
    tests = {}

    def close(key: str, obs: float, pred: float | None, tol: float) -> None:
        tests[key] = {
            "observed": float(obs),
            "predicted": None if pred is None else float(pred),
            "tolerance": float(tol),
            "ok": bool(pred is not None and abs(pred - obs) <= tol),
        }

    if np.ptp(y) >= floor:
        close("end", y[-1], p[-1], max(floor, 0.2 * np.ptp(y)))
    for label, sign in (("high", 1), ("low", -1)):
        v, w = sign * y, sign * p
        i = int(np.argmax(v))
        if i in (0, len(v) - 1) or np.sum(v == v[i]) != 1:
            continue
        if v[i] - v[0] >= floor:
            tol = max(floor, 0.2 * (v[i] - v[0]))
            j = int(np.argmax(w))
            close(label + "_level", y[i], p[i], tol)
            close(label + "_extreme", y[i], p[j], tol)
            when = t[j] if np.sum(w == w[j]) == 1 else None
            close(label + "_time", t[i], when, _window(t, i, 0.05 * (t[-1] - t[0])))
        observed = pair(v, floor)
        if observed is None:
            continue
        forecast = pair(w, floor)
        left, mid, right = observed["minutes"]
        width = 0.5 * min(t[mid] - t[left], t[right] - t[mid])
        for j, k in enumerate((left, mid, right)):
            when = t[forecast["minutes"][j]] if forecast else None
            close(f"{label}_turn{j + 1}", t[k], when, _window(t, k, width))
        for tag, k in (("first", left), ("second", right)):
            depth = v[k] - v[mid]
            pred = w[k] - w[mid]
            tests[label + "_swing_" + tag] = {
                "observed": float(depth),
                "predicted": float(pred),
                "ok": bool(0.5 * depth <= pred <= 2.0 * depth),
                "own_depth": float(forecast["dip"])
                if forecast and tag == "first"
                else None,
                "interval": [float(t[k]), float(t[mid])],
            }
    return tests


class Study(review.Study):
    """Include shape tests in every fine-grid review, independently of the optimizer."""

    def report(self, model, curve):
        report = super().report(model, curve)
        names = self.team.law.targets
        values = review.split(self.rows, names, curve.y)
        records = []
        for j, (r, y) in enumerate(zip(self.rows, values, strict=True)):
            for k, name in enumerate(names):
                features = trace(r["time"], r["targets"][name], y[name], self.sd[k])
                records.append({"row": j, "output": k, "tests": features})
        return report | {"shapes": records}


def lost(old: dict, new: dict) -> list[str]:
    """Compare each individual feature, without trading one event for another."""
    result = []
    for a, b in zip(old["shapes"], new["shapes"], strict=True):
        if (a["row"], a["output"]) != (b["row"], b["output"]) or a["tests"].keys() != b[
            "tests"
        ].keys():
            raise ValueError("Changed measured features")
        for key, item in a["tests"].items():
            other = b["tests"][key]
            if any(
                item.get(k) != other.get(k)
                for k in ("observed", "tolerance", "interval")
            ):
                raise ValueError("Changed feature definition")
            if item["ok"] and not other["ok"]:
                result.append(f"feature/{a['row']}/{a['output']}/{key}")
    return result


def counts(report: dict) -> dict:
    seen, ok = Counter(), Counter()
    for item in report["shapes"]:
        for key, check in item["tests"].items():
            seen[key] += 1
            ok[key] += int(check["ok"])
    return {key: [ok[key], n] for key, n in seen.items()}
