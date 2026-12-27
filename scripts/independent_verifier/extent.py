"""Post hoc size of the return, conditional on the precomputed measurement bands."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import figures, fit_panel, sources, training

DIAGNOSTIC = "978a1d9463646c63ff26be6de7f2c106d89a5eca03d4a2f7f4dfc8bc6867b9e7"


def extent(values: np.ndarray, radius: float) -> dict:
    """Enclose 1 - |last| / max |departure| for a simultaneous uniform band."""
    if (
        not math.isfinite(radius)
        or radius < 0
        or values.ndim != 1
        or len(values) < 2
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected at least two finite departures and a radius")
    peak = float(np.max(np.abs(values)))
    tail = abs(float(values[-1]))
    return {
        "peak": peak,
        "tail": tail,
        "fraction": 1 - tail / peak if peak else None,
        "lower": max(0.0, 1 - (tail + radius) / (peak - radius))
        if peak > radius
        else None,
        "upper": 1 - max(0.0, tail - radius) / (peak + radius)
        if peak > radius
        else None,
    }


def views(y: np.ndarray, obs: dict, scale: float) -> dict:
    """Use exactly the same sampled plateau and shared pre-step reference."""
    k = obs["prefix"][-1]
    t = obs["held"]
    a, b = y[obs["on"]], y[obs["off"]]
    width = scale * math.sqrt(1 + int(k > 0))
    indices = [k, *t]
    rounding = 64 * math.ulp(float(np.max(np.abs([a[indices], b[indices]]))))
    change = a[t] - a[k]
    return {
        "absolute": extent(change, width + rounding),
        "controlled": extent(change - (b[t] - b[k]), math.sqrt(2) * width + rounding),
    }


def case(root: Path, index: dict, task: dict, q: float) -> dict:
    packet = task["packet"]
    src = root / "packets" / packet
    fits = fit_panel.restore(
        src, root / "fits" / packet, index["results"][packet], index["plan"]
    )
    d = training.receive(src)
    name = d.brief.keys[task["target"]]
    i = d.brief.task.names("targets").index(name)
    recorded = np.asarray([r["targets"][name] for r in d.rows])
    points = [o for o in task["observations"] if len(o["held"]) >= 2]
    masks = np.split(d.measured, d.data.mesh.batch.sizes.cumsum()[:-1])
    for o in points:
        for j in (o["on"], o["off"]):
            if not np.r_[True, masks[j]][o["prefix"] + o["held"]].all():
                raise ValueError("Cannot infer size from an unmeasured knot")
    actual = [views(recorded, o, q * task["sigma"]) for o in points]
    models = {}
    for key in sorted(task["eligible"]):
        y = figures.fitted(d, fits[key])[:, i, :]
        models[key] = [
            {k: v["fraction"] for k, v in views(y, o, 0.0).items()} for o in points
        ]
    return {"observed": actual, "simulations": models}


def run(root: Path, *, verify=False) -> dict:
    """Do not use this descriptive quantity in model selection or the verifier."""
    folder = root / "measurement"
    data = ids.read(folder / "results.json", DIAGNOSTIC)
    index = ids.read(root / "fits/index.json", sources.FITS)
    inp = {
        "basis": DIAGNOSTIC,
        "fits": sources.FITS,
        "method": ids.sha(Path(__file__)),
        "curves": ids.sha(Path(figures.__file__)),
    }
    out = folder / "extent"
    with _lock(out):
        result = []
        for task in data["tasks"]:
            key = ids.content_hash([task[k] for k in ("packet", "source", "target")])
            pin = ids.content_hash([inp, key])

            def compute(t=task):
                return case(root, index, t, data["q"])

            if verify:
                ids.write(
                    out / (key + ".json"),
                    {"plan": pin, "value": locks.plain(compute())},
                )
            result.append(locks.stage(out, key, pin, compute))
        return ids.write(folder / "extent.json", inp | {"values": result})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    print("Return sizes", run(args.root, verify=args.verify)[ids.DIGEST])
