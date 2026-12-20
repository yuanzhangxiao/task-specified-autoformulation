"""Run an unchanged constructor on three small systems outside its exact vocabulary.

Only this evaluation harness sees the generating equations. Forecast requests
contain the available design and initial values, never the synthetic answers.
No input files from any of the development benchmarks are used.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_choice import policy
from scripts.graph_findings import replay
from scripts.graph_release import locks


def exchange(x, u):
    y, z, q = x
    a, b = u
    supply = z / (1.0 + np.exp(1.2 - 1.1 * y))
    return np.array(
        [
            1.0 + 0.4 * a - 0.74 * y + 0.53 * supply - 0.28 * (y - q),
            1.4 + 0.6 * b - 0.95 * z - 0.4 * supply,
            0.7 * (y - q) + 0.15 * b,
        ]
    )


def normal(x, u):
    y, m, h, z = x
    spin = 1.6 + 0.55 * m
    lift = 0.6 * (1.0 - h * h - z * z)
    return np.array(
        [
            1.8 * (np.tanh(1.3 * h + 0.4 * z + 0.1 * m) + 0.05 * m * m - y),
            1.9 * (u[0] - m),
            lift * h - spin * z + 0.35 * m,
            spin * h + lift * z,
        ]
    )


def delayed(x, u):
    y, z, h, v = x
    return np.array(
        [
            -1.5 * y + 1.9 * h / (1.0 + 0.2 * h * h) - 0.2 * v + 0.1 * u[1],
            -0.9 * z + 1.6 * y / (1.0 + y * y) + 0.15 * u[1] + 0.4 * h,
            3.0 * (u[0] - h),
            0.5 * (z - v),
        ]
    )


SYSTEMS = {"storage": exchange, "rotating": normal, "response": delayed}
FIT = tuple(range(8))
UNUSED = tuple(range(8, 12))


def schedule(key, i):
    """A few slow, brief, repeated and combined drives."""
    t = np.linspace(0.0, 16.0 if key == "rotating" else 8.0, 161)
    h = t / t[-1]

    def pulse(target, width=0.11):
        return np.maximum(0.0, 1.0 - abs(h - target) / width)

    a = [0.0, 0.0, 1.0, -0.7, 0.6, -1.0, 0.8, -0.4, 0.45, -0.55, 0.85, 0.65][i]
    u = [
        0 * h,
        0 * h,
        a * pulse(0.25),
        a * pulse(0.4),
        a * np.minimum(1.0, h * 6),
        a * np.minimum(1.0, h * 4),
        a * np.sin(2 * np.pi * h),
        a * np.sin(4 * np.pi * h),
        a * pulse(0.48, 0.18),
        a * np.minimum(1.0, h * 7),
        a * (pulse(0.18) - pulse(0.72)),
        a * np.sin(3 * np.pi * h),
    ][i]
    if key == "rotating":
        return t, u[:, None], [0.35 if i == 1 else 0.12, 0.0, -0.6, 0.45]
    if key == "storage":
        b = (i - 1.0) * 0.7
        v = np.sin(b * h) * np.cos(2 * h)
        return t, np.c_[u, v], [1.2 if i == 1 else 1.6, 1.0, 1.5]
    heights = [0, 0.7, 1.0, 1.45, 2.0, 0.8, 1.0, 1.0, 0.6, 1.7, 1.0, 1.2]
    impulse = heights[i] * pulse(0.16 if i not in (5, 9) else 0.4)
    if i in (4, 10):
        impulse += 0.8 * pulse(0.57)
    q = {6: 0.75, 7: -0.5, 10: 0.25, 11: -0.65}.get(i, 0.0) * pulse(0.27, 0.14)
    return t, np.c_[impulse, q], [0.0, 0.0, 0.0, 0.0]


def names(key, alt):
    a, b, x, y = (
        ("zap", "bay", "zone", "eta") if alt else ("one", "two", "alpha", "beta")
    )
    return ([a] if key == "rotating" else [a, b], [x, y] if key == "response" else [x])


def prose(key, alt):
    drivers, targets = names(key, alt)
    if key == "response":
        x, y = targets
        a, b = drivers
        return (
            f"Forecast {x} and {y}. Use measured initial values. "
            f"{a} must affect {x} through memory. {b} must affect {y}."
        )
    if key == "rotating":
        phrase = (
            "Command retention and sustained interaction with "
            "non-linear closed-loop output."
            if alt
            else "Input memory, persistent coupling and nonlinear "
            "feedback to the output."
        )
    else:
        phrase = (
            "Conservation with advection, generation and reciprocal transfer."
            if alt
            else "Balance of inflow, production and exchange."
        )
    return "\n".join(
        [
            "Required mechanisms:",
            "- " + phrase,
            "",
            "Target channels:",
            f"- {targets[0]}(t): measured signal",
            "Declared external inputs:",
            *[f"- {name}(t): imposed signal" for name in reversed(drivers)],
            "Supplied auxiliaries:",
            "- none",
            "Assume shared preparation, measured initial output and "
            "linearly interpolated inputs.",
        ]
    )


def example(key, alt, i, *, answer):
    """The second presentation changes identifiers, units and wording."""
    t, u, x = schedule(key, i)
    drivers, targets = names(key, alt)
    time = (2 * t if alt else t).tolist()
    driver = {
        k: ((0.5 if alt else 1.0) * v).tolist()
        for k, v in zip(drivers, u.T, strict=True)
    }
    common = {"time": time, "inputs": driver, "auxiliaries": {}, "covariates": {}}
    yscale = 4.0 if alt else 1.0
    if not answer:
        return common | {"initial": {k: x[j] * yscale for j, k in enumerate(targets)}}
    z = replay.piecewise(t, u, x, SYSTEMS[key])
    return common | {
        "trajectory_id": f"train_{i:03d}",
        "targets": {k: (yscale * z[:, j]).tolist() for j, k in enumerate(targets)},
    }


def build(dest, key, alt):
    text = prose(key, alt)
    rows = [example(key, alt, i, answer=True) for i in FIT]
    requests = [example(key, alt, i, answer=False) for i in UNUSED]
    root = dest / key / str(int(alt))
    decision = policy.train(root, text, rows)
    pred = policy.predict(root, requests)
    if pred["choice"] != decision["artifact_sha256"]:
        raise ValueError("Choice changed at issue time")
    scales = {
        name: float(np.concatenate([r["targets"][name] for r in rows]).std())
        for name in rows[0]["targets"]
    }
    result = sealed_write(
        root / "issued.json",
        {
            "contract": text,
            "training": content_hash(rows),
            "requests": content_hash(requests),
            "scales": scales,
            "result": pred,
        },
    )
    return key + "/" + str(int(alt)), result["artifact_sha256"]


def identity():
    return {
        "policy": policy.identity(),
        "study": content_hash(Path(__file__).read_text()),
        "generator": content_hash(Path(replay.__file__).read_text()),
    }


def train(root, workers):
    code = identity()
    with _lock(root):
        pin = locks.pin(
            root, {"tasks": sorted(SYSTEMS), "fit": FIT, "remaining": UNUSED}, code
        )
        records = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = [
                pool.submit(build, root, k, a) for k in SYSTEMS for a in (False, True)
            ]
            for task in as_completed(tasks):
                key, stamp = task.result()
                print(key, stamp, flush=True)
                records[key] = stamp
        if code != identity():
            raise ValueError("Changing study inputs")
        return sealed_write(root / "issued.json", {"plan": pin, "records": records})


def score(root):
    """Create reference outcomes only after the entire prediction panel is sealed."""
    with _lock(root):
        lock = sealed_read(root / "issued.json")
        plan = sealed_read(root / "plan.json")
        labels = {f"{k}/{a}" for k in SYSTEMS for a in (0, 1)}
        if (
            set(lock["records"]) != labels
            or lock["plan"] != plan["artifact_sha256"]
            or plan["code"] != identity()
        ):
            raise ValueError("Incomplete or changed study")
        runs = {k: sealed_read(root / k / "issued.json") for k in labels}
        if {k: v["artifact_sha256"] for k, v in runs.items()} != lock["records"]:
            raise ValueError("Different prediction")
        metrics = {}
        by_key = {}
        for k, v in sorted(runs.items()):
            key, variant = k.split("/")
            alt = variant == "1"
            scores = []
            series = []
            for i, r in zip(UNUSED, v["result"]["forecasts"], strict=True):
                truth = example(key, alt, i, answer=True)["targets"]
                methods = r["methods"]
                values = {}
                for a, m in methods.items():
                    pred = r["attempts"][m]["predicted"]
                    values[a] = float(
                        np.mean(
                            [
                                np.mean(
                                    (
                                        (np.array(x)[1:] - np.array(pred[n])[1:])
                                        / v["scales"][n]
                                    )
                                    ** 2
                                )
                                for n, x in truth.items()
                            ]
                        )
                    )
                series.append(
                    [
                        np.asarray(r["attempts"][methods["selected"]]["predicted"][c])
                        / (4.0 if alt else 1.0)
                        for c in names(key, alt)[1]
                    ]
                )
                scores.append({"i": i, "methods": methods, "nmse": values})
            metrics[k] = {
                "events": scores,
                "mean": float(np.mean([s["nmse"]["selected"] for s in scores])),
            }
            by_key[k] = np.array(series)
        changes = {
            k: float(np.max(abs(by_key[k + "/0"] - by_key[k + "/1"]))) for k in SYSTEMS
        }
        return sealed_write(
            root / "scores.json",
            {
                "issued": lock["artifact_sha256"],
                "records": metrics,
                "max_change": changes,
            },
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--workers", default=1, type=int)
    args = p.parse_args()
    print(train(args.root, args.workers)["artifact_sha256"], flush=True)
    print(score(args.root)["artifact_sha256"], flush=True)


if __name__ == "__main__":
    main()
