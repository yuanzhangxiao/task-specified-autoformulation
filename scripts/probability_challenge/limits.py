"""Power audit after scoring. Simulation truth never enters inference."""

from __future__ import annotations

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.ordered_assessment import geometry, storage

from . import score, systems, transfer


def maximum(energy: float, alpha: float = 0.025) -> float:
    """Best level-alpha test of the zero vector against a known Gaussian shift."""
    if not 0 < alpha < 1 or not 0 <= energy < np.inf:
        raise ValueError("Invalid squared shift or error probability")
    return float(ndtr(ndtri(alpha) + np.sqrt(energy)))


def _parameters(seed: int, reps: int):
    """Recover only the generator's rival contrasts. Verify these independently on B."""
    gen = np.random.default_rng(seed)
    for name, regime, _ in product(transfer.FAMILIES, transfer.REGIMES, range(reps)):
        first, second, *_ = np.random.SeedSequence(
            int.from_bytes(gen.bytes(16), "little")
        ).spawn(10)
        rng, names = np.random.default_rng(first), np.random.default_rng(second)
        block = names.bytes(12).hex()
        roles = rng.permutation(int(rng.integers(2, 5))).tolist()
        n = int(rng.choice([18, 22, 26, 32]))
        h = float(rng.uniform(3.0, 10.0) / n)
        sd = float(rng.uniform(0.045, 0.145))
        g = float(
            rng.choice([-1, 1]) * rng.uniform(*systems.GAINS.get(regime, (0.35, 0.62)))
        )
        yield block, (name, regime, roles[:2], h, sd, g)


def energies(d, params) -> dict:
    """Map the exact noiseless terms through the public design contrast operator."""
    label = d.truth
    f, regime, (u, v), dt, sd, gain = params
    if (f, regime, u, dt, sd) != (
        label["family"],
        label["regime"],
        d.public["query"],
        d.public["time"][1],
        d.public["sd"],
    ):
        raise ValueError("Inconsistent generator parameters")
    out = {"id": d.identifier, "class": label["class"], "regime": regime, "family": f}
    for panel in ("a", "b"):
        x = np.array(d.public[panel]["x"])
        drive, w = x[:, u], x[:, v]
        if regime == "unexcited":
            drive = drive * np.maximum(w, 0.0)
        signals = (np.zeros_like(w), *transfer.laws(f, drive, w, dt))
        # The background depends on other inputs only. It cancels in both blocks.
        truth = gain * signals["NCH".index(label["class"])]
        mean = truth[:, 1:].ravel() / sd
        for k, m in zip(("x", "z"), geometry.build(x, u).basis(), strict=True):
            shift = m @ mean
            out[panel + k] = float(shift @ shift)
            if panel == "b":
                n, size = label[k]
                if len(shift) != n or not np.isclose(
                    out[panel + k],
                    n * ((size or 0) / sd) ** 2 / 2,
                    rtol=1e-10,
                    atol=1e-12,
                ):
                    raise ValueError(
                        "Different power from paired oracle and projections"
                    )
    return out


def _group(rows: list[dict]) -> dict:
    result = {}
    for question, classes, cols in (("effect", "CH", "xz"), ("history", "H", "z")):
        eligible = [r for r in rows if r["class"] in classes]
        if not eligible:
            continue
        summary = {"n": len(eligible)}
        for name in ("a", "b", "ab"):
            size = [sum(r[p + c] for p in name for c in cols) for r in eligible]
            summary[name] = {
                "mean_optimal_power": float(np.mean([maximum(s) for s in size])),
                "exact_zero": sum(s == 0 for s in size),
            }
        result[question] = summary
    return result


def run(folder: Path, receipt: str, output: Path):
    ref = storage.read(folder / "score.json", receipt)
    labels = storage.read(folder / "data/labels.json", ref["labels"])
    manifest = storage.read(folder / "data/manifest.json", ref["manifest"])
    if ids.sha(folder / "scores/cases.csv") != ref["table"]:
        raise ValueError("Changed primary results")
    with (folder / "scores/cases.csv").open() as f:
        listed = [r["id"] for r in csv.DictReader(f)]
    if len(listed) != len(labels) or set(listed) != set(labels):
        raise ValueError("Incomplete comparison")
    with _lock(output):
        files = (
            __file__,
            score.__file__,
            systems.__file__,
            transfer.__file__,
            geometry.__file__,
        )
        token = locks.pin(
            output,
            {"reference": receipt},
            {Path(f).name: ids.sha(Path(f)) for f in files},
        )
        params = dict(_parameters(transfer.SEED, transfer.REPEATS))
        rows = []
        for i in sorted(labels):
            public = storage.read(folder / "data/public" / (i + ".json"), manifest[i])
            d = systems.Draw(i, public, {}, labels[i])
            rows.append(energies(d, params[labels[i]["block"]]))
        data = locks.stage(
            output,
            "diagnostics",
            token,
            lambda: {
                k: _group([r for r in rows if r["regime"] == k])
                for k in transfer.REGIMES
            },
        )
        return {
            "summary": storage.export(output / "limits.json", data),
            "cases": score.table(output / "shifts.csv", rows),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--receipt", required=True)
    p.add_argument("--output", type=Path, required=True)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
