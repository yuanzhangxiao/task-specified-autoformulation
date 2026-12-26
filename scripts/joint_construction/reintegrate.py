"""Post-selection check with independent scalar equations and adaptive integration.

Only the committed trajectory is compared to this replay. No truth is read,
no coefficient changes, and the check can never replace a forecast.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from scipy.integrate import solve_ivp

from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import deploy
from .training import Sources


def factor(kind: str, value: float, width: float) -> float:
    if kind == "level":
        return value
    if not width > 0:
        raise ValueError("Missing positive scale")
    z = value / width
    if kind == "hill":
        return z**2 / (1 + z**2)
    if kind == "inhibit":
        return 1 / (1 + z**2)
    if kind == "sat":
        return z / (1 + abs(z))
    if kind in ("sin", "log", "tanh"):
        return {"sin": math.sin, "log": math.asinh, "tanh": math.tanh}[kind](z)
    raise ValueError("Outside the signed process grammar")


def unpack(model: dict, theta: list, targets: int):
    """Reconstruct the parameter order independently of the CasADi field."""
    flows = model["flows"]
    params = iter(theta[len(flows) :])
    widths = [1.0 if f["shape"] == "level" else next(params, None) for f in flows]
    starts = [0.0 if w == "zero" else next(params, None) for w in model["hidden"]]
    if (
        len(theta) < len(flows)
        or None in widths + starts
        or list(params)
        or any(w <= 0 for w in widths)
    ):
        raise ValueError("Unexpected coefficient vector")
    states = [f"y{i + 1}" for i in range(targets)] + [
        f"z{i + 1}" for i in range(len(starts))
    ]
    return states, starts, widths


def predict(names: dict, settings: dict, record: dict, q: dict) -> dict:
    """DOP853 with a fresh interval at every forcing knot and no output resets."""
    theta = record["result"]["theta"]
    model = record["option"]["model"]
    flows = model["flows"]
    states, hidden, width = unpack(model, theta, len(q["initial"]))
    outputs = [names[k] for k in states if k.startswith("y")]
    scales = settings["scale"]
    values = [q["initial"][name] / scales[name] for name in outputs] + hidden
    curves = {n: [q["initial"][n]] for n in outputs}
    xlen = len(q["time"])
    forced = (
        q["inputs"]
        | q["auxiliaries"]
        | {k: [v] * xlen for k, v in q["covariates"].items()}
    )
    aliases = {k: v for k, v in names.items() if k.startswith("u")}
    if set(aliases.values()) != set(forced):
        raise ValueError("Unexpected forcing layout")
    for i in range(xlen - 1):
        dt = (q["time"][i + 1] - q["time"][i]) / settings["duration"]
        left = {k: forced[n][i] / scales[n] for k, n in aliases.items()}
        slope = {
            k: (forced[n][i + 1] - forced[n][i]) / scales[n] / dt
            for k, n in aliases.items()
        }

        def rhs(t, x, left=left, slope=slope):
            v = dict(zip(states, x, strict=True))
            v.update((k, left[k] + t * slope[k]) for k in left)
            dy = dict.fromkeys(states, 0.0)
            for idx, term in enumerate(flows):
                rate = theta[idx]
                if term["factors"]:
                    head, *tail = term["factors"]
                    rate *= factor(term["shape"], v[head], width[idx])
                    for k in tail:
                        rate *= v[k]
                for end in term["effects"]:
                    dy[end[1:]] += rate if end[0] == "+" else -rate
            return list(dy.values())

        sol = solve_ivp(rhs, (0.0, dt), values, method="DOP853", atol=1e-12, rtol=1e-10)
        if not sol.success or sol.t[-1] != dt:
            raise ValueError("Independent integration stopped early")
        values = sol.y[:, -1]
        for j, n in enumerate(outputs):
            curves[n].append(float(values[j]) * scales[n])
    return curves


def compare(src: Sources, pin: str):
    root = src.root
    book = ids.read(root / "predictions/manifest.json", pin)
    config = ids.read(root / "lock.json", book["lock"])
    membership = ids.read(root / "requests/manifest.json", book["request"])
    selections = deploy.decisions(src, config["selection"])
    folder = root / "independent"
    tag = {"predictions": pin, "algorithm": ids.sha(Path(__file__))}
    receipts = {}
    for key, (b, entry) in selections.items():
        questions = ids.read(
            root / "requests" / key / "questions.json", membership["tasks"][key]
        )
        forecasts = ids.read(
            root / "predictions" / key / "curves.json", book["tasks"][key]
        )
        stats = {}
        receipt = folder / key / "comparison.json"
        if receipt.exists():
            from autoformalism.rebuttal.prefit_replay import sealed_read

            saved = sealed_read(receipt)
            if saved["key"] != key or any(saved[k] != v for k, v in tag.items()):
                raise ValueError("Different forecast replay")
            stats = saved["events"]
        else:
            for item in questions["request"]["batch"]:
                slot = item["slot"]
                primary = forecasts["responses"][slot]["forecasts"][config["primary"]]
                if (
                    primary["curve"]["fallback"]
                    or primary["served"] not in entry["records"]
                ):
                    stats[slot] = None
                    continue
                selected = entry["records"][primary["served"]]
                if primary["served"] != entry["choices"][config["primary"]]["key"]:
                    raise ValueError("Wrong model")
                calculated = predict(
                    b.keys, entry["settings"], selected, item["schedule"]
                )
                stats[slot] = {}
                for target, curve in calculated.items():
                    actual = primary["curve"]["targets"][target]
                    sd = entry["settings"]["sd"][target]
                    gap = [abs(y - v) / sd for y, v in zip(curve, actual, strict=True)]
                    stats[slot][target] = {"max_sd": max(gap), "max": max(gap) * sd}
        receipts[key] = ids.write(
            receipt, locks.plain(tag | {"key": key, "events": stats})
        )[ids.DIGEST]
        print(
            key,
            max(
                (s["max_sd"] for v in stats.values() if v for s in v.values()),
                default=None,
            ),
            flush=True,
        )
    return ids.write(folder / "manifest.json", tag | {"tasks": receipts})[ids.DIGEST]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("predictions")
    args = parser.parse_args()
    print(compare(Sources.at(args.base, args.root), args.predictions))
