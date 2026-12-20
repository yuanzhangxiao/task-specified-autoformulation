"""Issue input-only forecasts at two prescribed starts before opening outcomes."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.orion_feedback import data
from scripts.orion_grouped import cold

from . import feedback, return_study, schedules

SEED = 20261220
DRAWS = 4


def design(rows: list[dict]) -> list[dict]:
    """Pair initial extremes in training under identical new input schedules."""
    source, target, _, _ = data.prepare(rows)
    trials = [data.event(e, source, target, training=True) for e in rows]
    t = trials[0].t
    if any(not np.array_equal(e.t, t) for e in trials):
        raise ValueError("Need a common clock")
    starts = [e.y[0] for e in trials]
    origin = float(np.median([e.u[0] for e in trials]))
    values = np.vstack([e.u for e in trials])
    positive, negative = values.max() - origin, origin - values.min()
    if min(positive, negative) <= 0 or max(starts) == min(starts):
        raise ValueError("Need distinct starts and two signed input directions")
    h = (t - t[0]) / (t[-1] - t[0])
    requests = []
    streams = np.random.SeedSequence(SEED).spawn(len(schedules.SHAPES))
    for name, stream in zip(schedules.SHAPES, streams, strict=True):
        rng = np.random.default_rng(stream)
        for i in range(DRAWS):
            fraction = rng.uniform(0.30, 0.95)
            z = (-1) ** i * schedules.shape(h, name, rng)
            u = origin + fraction * z * np.where(z >= 0, positive, negative)
            pair = {"shape": name}
            for key, y in (("low", min(starts)), ("high", max(starts))):
                pair[key] = {
                    "inputs": {source: u.tolist()},
                    "time": t.tolist(),
                    "initial": {target: float(y)},
                    "covariates": {},
                    "auxiliaries": {},
                }
            requests.append(pair)
    return requests


def identity() -> dict:
    return {
        "training": return_study.identity(),
        "seed": SEED,
        "issuer": content_hash(Path(__file__).read_text()),
        "design": content_hash(Path(schedules.__file__).read_text()),
    }


def setup(public: Path, full: Path, fit: Path):
    rows, chosen = return_study.locked_decision(fit, public, full)
    requests = design(rows)
    labels = chosen["choices"]
    models = {k: chosen["trials"][k]["model"] for k in sorted(set(labels.values()))}
    conf = {
        "decision": chosen["artifact_sha256"],
        "design": content_hash(requests),
        "choices": labels,
        "models": content_hash(models),
    }
    return rows, models, requests, conf


def issue(root: Path, public: Path, full: Path, fit: Path):
    cold.separate(root, [public, full, fit])
    _, models, pairs, conf = setup(public, full, fit)
    with _lock(root):
        code = identity()
        key = locks.pin(root, conf, code)
        ledger = {}
        for label, model in models.items():
            ledger[label] = [
                {
                    side: locks.stage(
                        root,
                        f"request-{label}-{i}-{side}",
                        key,
                        partial(feedback.forecast, model, pair[side]),
                    )
                    for side in ("low", "high")
                }
                for i, pair in enumerate(pairs)
            ]
        if identity() != code:
            raise ValueError("Changed prediction implementation")
        return sealed_write(root / "issued.json", {"plan": key, "predictions": ledger})


def locked(root: Path, public: Path, full: Path, fit: Path):
    rows, models, pairs, conf = setup(public, full, fit)
    key = cold.check_plan(root, conf, identity())
    result = sealed_read(root / "issued.json")
    forecast = result["predictions"]
    if result["plan"] != key or set(forecast) != set(models):
        raise ValueError("Unrelated forecast")
    for label, series in forecast.items():
        if len(series) != len(pairs):
            raise ValueError("Missing forecasts")
        for i, pred in enumerate(series):
            if set(pred) != {"low", "high"}:
                raise ValueError("Unpaired observations")
            for side in pred:
                evidence = sealed_read(root / f"request-{label}-{i}-{side}.json")
                if evidence["plan"] != key or evidence["value"] != pred[side]:
                    raise ValueError("Changed trajectory")
    return rows, pairs, conf, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "public", "full", "fit"):
        p.add_argument("--" + k, type=Path, required=True)
    result = issue(**vars(p.parse_args()))
    print(result["artifact_sha256"])


if __name__ == "__main__":
    main()
