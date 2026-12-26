"""Independent DOP853 solution at frozen parameters for every issued equation."""

from __future__ import annotations

import argparse
import math
from itertools import pairwise
from pathlib import Path

from scipy.integrate import solve_ivp
from scipy.special import expit

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.joint_construction import reintegrate, training

from . import serve, study


def transform(kind, x, width, gap):
    """Scalar implementations independent of symbolic derivatives and readouts."""
    if kind == "level":
        return x
    if kind == "sat":
        return x / (width + abs(x))
    if kind == "asinh":
        return math.asinh(x / width)
    if kind == "tanh":
        return math.tanh(x / width)
    if kind == "log":
        return math.copysign(math.log1p(abs(x) / width), x)
    if kind == "ratio":
        h = abs(x) * gap / (width * (width + gap + abs(x)))
        return math.copysign(math.log1p(h), x)
    raise ValueError("Unsupported driver mapping")


def compute(names, settings, rec, q):
    """Integrate the scalar memory, respecting the forcing interpolation at knots."""
    if "model" in rec["option"]:
        return reintegrate.predict(names, settings, rec, q)
    m = rec["option"]["readout"]
    alias = names[m["target"]]
    drive = names[m["source"]]
    unit = settings["scale"][alias]
    y = q["initial"][alias] / unit
    series = (q["inputs"] | q["auxiliaries"])[drive]
    u = [v / settings["scale"][drive] for v in series]
    p = iter(rec["result"]["theta"])
    a, b, c = next(p), next(p), next(p)
    w = next(p) if m["drive"] != "level" else 1.0
    gap = next(p) if m["drive"] == "ratio" else 0.0
    coeff = next(p) if m["feedback"] == "mixed" else 0.0
    ceiling = m["maximum"] + next(p) if m["link"] == "odds" else None
    if list(p) or len(u) != len(q["time"]):
        raise ValueError("Unknown coefficient or clock")
    power = {"linear": 1, "quadratic": 2, "cubic": 3, "mixed": 1}[m["feedback"]]
    start = transform(m["drive"], u[0], w, gap)

    def read(x, v):
        offset = x + c * (transform(m["drive"], v, w, gap) - start)
        if m["link"] == "linear":
            return y + offset
        if m["link"] == "log":
            return y * math.exp(offset)
        if m["link"] != "odds" or not 0 < y < ceiling:
            raise ValueError("Invalid readout")
        return float(ceiling * expit(math.log(y) - math.log(ceiling - y) + offset))

    z = 0.0
    out = [q["initial"][alias]]
    for i, (left, right) in enumerate(pairwise(q["time"])):
        dt = (right - left) / settings["duration"]

        def rhs(t, x, delta=dt, origin=u[i], end=u[i + 1]):
            val = read(x[0], origin + (end - origin) * t / delta)
            return [a - b * val**power - coeff * val**3]

        sol = solve_ivp(rhs, (0.0, dt), [z], method="DOP853", rtol=1e-10, atol=1e-12)
        if not sol.success or sol.t[-1] != dt:
            raise ValueError("Independent replay stopped")
        z = sol.y[0, -1]
        out.append(float(read(z, u[i + 1]) * unit))
    return {alias: out}


def compare_event(b, entry, q, reply):
    """Every selected equation gets the same comparison, including non-primaries."""
    if (
        reply["design"] != ids.content_hash(q)
        or reply["forecasts"].keys() != entry["choices"].keys()
    ):
        raise ValueError("Forecast mismatch")
    seen = {}
    stats = {}
    for name, forecast in reply["forecasts"].items():
        key = entry["choices"][name]["key"]
        if forecast["selected"] != key:
            raise ValueError("Changed choice")
        if forecast["curve"]["fallback"] or key not in entry["records"]:
            stats[key] = None
            continue
        if key in seen:
            if seen[key] != forecast["curve"]:
                raise ValueError("Changed same equation")
            continue
        seen[key] = forecast["curve"]
        values = compute(b.keys, entry["settings"], entry["records"][key], q)
        observed = forecast["curve"]["targets"]
        ids.exact(observed, set(values))
        gaps = {}
        for target, curve in values.items():
            diff = [abs(w - v) for w, v in zip(curve, observed[target], strict=True)]
            if not all(map(math.isfinite, diff)):
                raise ValueError("Nonfinite independent rollout")
            gaps[target] = {
                "maximum": max(diff),
                "max_sd": max(diff) / entry["settings"]["sd"][target],
            }
        stats[key] = gaps
    return stats


def compare(src, predictions, *, verify=False):
    root = src.root
    book = ids.read(root / "predictions/manifest.json", predictions)
    lock = ids.read(root / "lock.json", book["lock"])
    selected = serve.decisions(src, lock["selection"])
    roster = ids.read(root / "requests/manifest.json", book["request"])
    if (
        roster["lock"] != book["lock"]
        or not roster["tasks"].keys() == book["tasks"].keys() == selected.keys()
    ):
        raise ValueError("Different tasks or schedule")
    folder = root / "independent"
    tag = {
        "predictions": predictions,
        "algorithm": ids.sha(Path(__file__)),
        "sources": study.fingerprint((reintegrate,)),
    }
    out = {}
    for k, (b, entry) in selected.items():
        questions = ids.read(
            root / "requests" / k / "questions.json", roster["tasks"][k]
        )
        response = ids.read(root / "predictions" / k / "curves.json", book["tasks"][k])
        if (
            response["request"] != questions[ids.DIGEST]
            or not response["key"] == k == questions["key"]
        ):
            raise ValueError("Different requests")
        path = folder / k / "verification.json"
        if path.exists() and not verify:
            item = sealed_read(path)
            if item["key"] != k or any(item[n] != v for n, v in tag.items()):
                raise ValueError("Unrelated audit")
        else:
            events = {}
            for row in questions["request"]["batch"]:
                label = row["slot"]
                events[label] = compare_event(
                    b, entry, row["schedule"], response["responses"][label]
                )
            if events.keys() != response["responses"].keys():
                raise ValueError("Changed event count")
            item = ids.write(path, locks.plain(tag | {"key": k, "events": events}))
        out[k] = item[ids.DIGEST]
        print("Reintegrated", k[:7], len(item["events"]), flush=True)
    return ids.write(folder / "manifest.json", tag | {"tasks": out})[ids.DIGEST]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("predictions")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    print(compare(training.Sources.at(a.base, a.root), a.predictions, verify=a.verify))
