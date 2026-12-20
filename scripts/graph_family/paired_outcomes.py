"""Score paired synthetic interventions only after every selected fit is frozen."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.orion_grouped import cold

from . import evaluate, paired_starts
from . import generation_check as generator

SIDES = ("low", "high")


def limits(truth: list[dict], sd: float) -> dict:
    """Relax time evolution to a nonnegative response at every sample."""
    if not truth or not 0 < sd < np.inf:
        raise ValueError("Need pairs on one common scale")
    delta = np.array([np.subtract(w["high"], w["low"]) for w in truth]) / sd
    if (
        not np.isfinite(delta).all()
        or delta.ndim != 2
        or delta.shape[1] < 2
        or not np.all(delta[:, 0] > 0)
    ):
        raise ValueError("Unordered initial values")
    z = delta[:, 1:]
    means = np.maximum(z.mean(axis=0), 0.0)
    lower = float(np.mean(np.minimum(z, 0.0) ** 2))
    shared = float(np.mean((z - means) ** 2))
    return {
        "order_difference": lower,
        "order_nmse": lower / 4,
        "shared_difference": shared,
        "shared_nmse": shared / 4,
        "crossings": int(np.sum(z.min(axis=1) < 0)),
    }


def measure(truth: list[dict], predicted: list[dict], scale: float) -> dict:
    pairs = []
    for y, pair in zip(truth, predicted, strict=True):
        scores = {s: evaluate.one(pair[s], np.asarray(y[s]), scale) for s in SIDES}
        if any("failure" in rec or rec["review"] for rec in scores.values()):
            pairs.append({"review": scores})
            continue
        obs = np.subtract(y["high"], y["low"])[1:]
        est = np.subtract(pair["high"]["predicted"], pair["low"]["predicted"])[1:]
        pairs.append(
            {
                "mean": fmean(w["nmse"] for w in scores.values()),
                "contrast": float(np.mean(((obs - est) / scale) ** 2)),
                "scores": scores,
            }
        )
    valid = bool(pairs) and all("review" not in v for v in pairs)
    return {
        "pairs": pairs,
        "review": sum("review" in w for w in pairs),
        **{
            k: fmean(v[k] for v in pairs) if valid else None
            for k in ("mean", "contrast")
        },
    }


def score(root: Path, public: Path, full: Path, fit: Path, issued: Path, system: str):
    cold.separate(root, [public, full, fit, issued])
    rows, schedules, conf, receipt = paired_starts.locked(issued, public, full, fit)
    code = {
        "pre": paired_starts.identity(),
        "scoring": {
            Path(m.__file__).name: content_hash(Path(m.__file__).read_text())
            for m in (
                generator,
                generator.fixture,
                generator.replay,
                generator.graph_transfer_check,
            )
        },
        "test": content_hash(Path(__file__).read_text()),
    }
    with _lock(root):
        tag = locks.pin(
            root, {"system": system, "issued": receipt["artifact_sha256"]}, code
        )
        sd, err = generator.verify(system, rows)
        truth = [
            {
                s: locks.stage(
                    root,
                    f"response-{i}-{s}",
                    tag,
                    partial(generator.generate, system, pair[s]),
                )
                for s in SIDES
            }
            for i, pair in enumerate(schedules)
        ]
        result = {
            k: measure(truth, pred, sd) for k, pred in receipt["predictions"].items()
        }
        return sealed_write(
            root / "results.json",
            {
                "plan": tag,
                "issued": receipt["artifact_sha256"],
                "decisions": conf["choices"],
                "target": truth,
                "norm": sd,
                "generator_sd_gap": err,
                "limits": limits(truth, sd),
                "results": result,
            },
        )


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "public", "full", "fit", "issued"):
        arg.add_argument("--" + k, required=True, type=Path)
    arg.add_argument("--system", required=True, choices=("rotation", "feedback"))
    record = score(**vars(arg.parse_args()))
    print(record["artifact_sha256"], record["limits"])
    for k, v in record["results"].items():
        print(k, v["mean"], v["contrast"], v["review"])


if __name__ == "__main__":
    main()
